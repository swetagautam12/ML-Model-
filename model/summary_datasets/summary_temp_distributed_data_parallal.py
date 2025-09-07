import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, random_split, DistributedSampler
from torchinfo import summary
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import matplotlib.patches as mpatches
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torch.cuda.amp import autocast, GradScaler
import time, gc

# ========== Dataset ==========
class WeatherDataset(Dataset):
    def _init_(self, file_path, input_seq=5, output_seq=5):
        self.ds = xr.open_dataset(file_path)
        self.data = self.ds.to_array().squeeze().values  # [T, H, W]
        self.data = np.nan_to_num(self.data, nan=0.0)
        self.input_seq = input_seq
        self.output_seq = output_seq
        self.samples = [
            (self.data[i:i+input_seq], self.data[i+input_seq:i+input_seq+output_seq])
            for i in range(len(self.data) - input_seq - output_seq)
        ]

    def _len_(self): return len(self.samples)

    def _getitem_(self, idx):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.float32).unsqueeze(1), torch.tensor(y, dtype=torch.float32).unsqueeze(1)

# ========== Model ==========
class STConvS2S(nn.Module):
    def _init_(self, in_channels=1, hidden_channels=16, kernel_size=3):
        super(STConvS2S, self)._init_()
        padding = kernel_size // 2
        self.temporal = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, (3, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(hidden_channels),
            nn.LeakyReLU()
        )
        self.spatial = nn.Sequential(
            nn.Conv3d(hidden_channels, hidden_channels, (1, kernel_size, kernel_size), padding=(0, padding, padding)),
            nn.BatchNorm3d(hidden_channels),
            nn.LeakyReLU(),
            nn.Conv3d(hidden_channels, 1, (1, kernel_size, kernel_size), padding=(0, padding, padding))
        )

    def forward(self, x):
        x = self.temporal(x)
        return self.spatial(x)

# ========== Training ==========
def train(rank, world_size, dataset_path, input_seq=5, output_seq=5, epochs=20, batch_size=1, lr=1e-3):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')
    gc.collect(); torch.cuda.empty_cache()

    dataset = WeatherDataset(dataset_path, input_seq, output_seq)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_set, test_set = random_split(dataset, [train_size, test_size])
    train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(train_set, batch_size=batch_size, sampler=train_sampler)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False)

    model = STConvS2S().to(device)

    if rank == 0:
        # Dummy input for model summary
        dummy_input = torch.zeros((batch_size, input_seq, 1, dataset.data.shape[1], dataset.data.shape[2]), device=device)
        dummy_input = dummy_input.permute(0, 2, 1, 3, 4)  # [B, C, T, H, W]
        print("\n[Model Summary]")
        summary(model, input_data=dummy_input)

    model = DDP(model, device_ids=[rank])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scaler = GradScaler()

    if rank == 0:
        train_losses, rmse_list, mae_list, mse_list, r2_list = [], [], [], [], []
        start_time = time.time()

    for epoch in range(epochs):
        model.train()
        train_sampler.set_epoch(epoch)
        total_loss = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            inputs = inputs.permute(0, 2, 1, 3, 4)
            targets = targets.permute(0, 2, 1, 3, 4)

            optimizer.zero_grad()
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        if rank == 0:
            train_losses.append(avg_loss)
            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")

        # Evaluation
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                inputs = inputs.permute(0, 2, 1, 3, 4)
                targets = targets.permute(0, 2, 1, 3, 4)
                with autocast():
                    outputs = model(inputs)
                if rank == 0:
                    y_true.append(targets.cpu().numpy())
                    y_pred.append(outputs.cpu().numpy())

        if rank == 0:
            y_true_np = np.concatenate(y_true, axis=0).flatten()
            y_pred_np = np.concatenate(y_pred, axis=0).flatten()
            mask = ~np.isnan(y_true_np) & ~np.isnan(y_pred_np)

            rmse = np.sqrt(mean_squared_error(y_true_np[mask], y_pred_np[mask]))
            mae = mean_absolute_error(y_true_np[mask], y_pred_np[mask])
            mse = mean_squared_error(y_true_np[mask], y_pred_np[mask])
            r2 = r2_score(y_true_np[mask], y_pred_np[mask])
            rmse_list.append(rmse); mae_list.append(mae); mse_list.append(mse); r2_list.append(r2)

    if rank == 0:
        train_time = time.time() - start_time
        print(f"\n--- Final Evaluation ---")
        print(f"RMSE: {rmse:.4f}, MAE: {mae:.4f}, MSE: {mse:.4f}, R\u00b2: {r2:.4f}")
        print(f"Training Time: {train_time:.2f} seconds")

        # Metrics Plot
        epochs_range = range(1, epochs + 1)
        plt.figure(figsize=(15, 8))
        plt.subplot(2, 3, 1); plt.plot(epochs_range, train_losses, 'b-o'); plt.title("Training Loss")
        plt.subplot(2, 3, 2); plt.plot(epochs_range, rmse_list, 'g-o'); plt.title("RMSE")
        plt.subplot(2, 3, 3); plt.plot(epochs_range, mae_list, 'orange'); plt.title("MAE")
        plt.subplot(2, 3, 4); plt.plot(epochs_range, mse_list, 'purple'); plt.title("MSE")
        plt.subplot(2, 3, 5); plt.plot(epochs_range, r2_list, 'red'); plt.title("R\u00b2 Score")
        plt.tight_layout(); plt.show()

        # Map Plot
        try:
            mean_true = np.mean(np.concatenate(y_true, axis=0), axis=0).squeeze()
            mean_pred = np.mean(np.concatenate(y_pred, axis=0), axis=0).squeeze()
            if mean_true.ndim == 3: mean_true = mean_true[0]; mean_pred = mean_pred[0]

            levels = [20, 25, 30, 35, 40, 45, 50]
            weather_labels = ['Cool', 'Mild', 'Warm', 'Hot', 'Very Hot', 'Extreme']
            cmap = plt.get_cmap('coolwarm')
            norm = BoundaryNorm(levels, ncolors=cmap.N, clip=True)

            fig, axs = plt.subplots(1, 2, figsize=(15, 6))
            im1 = axs[0].imshow(mean_true, cmap=cmap, norm=norm); axs[0].set_title('Mean Ground Truth')
            plt.colorbar(im1, ax=axs[0], ticks=levels).set_label('Temp (\u00b0C)')
            im2 = axs[1].imshow(mean_pred, cmap=cmap, norm=norm); axs[1].set_title('Mean Prediction')
            plt.colorbar(im2, ax=axs[1], ticks=levels).set_label('Temp (\u00b0C)')

            patches = [mpatches.Patch(color=cmap(norm((levels[i]+levels[i+1])/2)), label=f"{levels[i]}\u2013{levels[i+1]}\u00b0C: {weather_labels[i]}")
                       for i in range(len(weather_labels))]
            plt.figlegend(handles=patches, loc='lower center', ncol=len(weather_labels), fontsize=9, frameon=True)
            plt.suptitle("Spatiotemporal Forecast Visualization", fontsize=14)
            plt.tight_layout(rect=[0, 0.1, 1, 0.95])
            plt.show()
        except Exception as e:
            print(f"Map visualization error: {e}")

    dist.destroy_process_group()

# ========== Entry Point ==========
if __name__ == "_main_":
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"
    dataset_path = "/home/hemant/Desktop/DATASET/temperature_1/p1_Tmax_Summer_rcp45_mean_v1.0.nc"
    world_size = torch.cuda.device_count()
    torch.multiprocessing.spawn(train, args=(world_size, dataset_path), nprocs=world_size)