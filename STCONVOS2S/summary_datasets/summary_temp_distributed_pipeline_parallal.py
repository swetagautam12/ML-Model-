import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torchinfo import summary  # <-- Added

# ========================= Dataset Loader =========================
class WeatherDataset(Dataset):
    def _init_(self, file_path, input_seq=5, output_seq=5):
        self.ds = xr.open_dataset(file_path)
        self.data = self.ds.to_array().transpose('time', 'lat', 'lon', 'variable').values
        self.data = self.data[..., 0]  # Remove last dim → [T, H, W]
        self.data = np.nan_to_num(self.data)  # Remove NaNs
        self.data = (self.data - np.mean(self.data)) / (np.std(self.data) + 1e-8)  # Normalize

        self.input_seq = input_seq
        self.output_seq = output_seq

    def _len_(self):
        return len(self.data) - self.input_seq - self.output_seq

    def _getitem_(self, idx):
        x = self.data[idx:idx + self.input_seq]
        y = self.data[idx + self.input_seq:idx + self.input_seq + self.output_seq]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

# ========================= STConvS2S Model =========================
class STConvS2S(nn.Module):
    def _init_(self):
        super(STConvS2S, self)._init_()
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Conv3d(32, 16, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 1, kernel_size=(3, 3, 3), padding=1)
        )

    def forward(self, x):
        x = x.unsqueeze(1)  # Add channel: [N, 1, T, H, W]
        x = self.encoder(x)
        x = self.decoder(x)
        return x.squeeze(1)  # Remove channel: [N, T, H, W]

# ========================= Metrics =========================
def compute_metrics(y_true, y_pred):
    y_true = y_true.cpu().numpy()
    y_pred = y_pred.cpu().numpy()
    return {
        'RMSE': (mean_squared_error(y_true.flatten(), y_pred.flatten())),
        'MAE': mean_absolute_error(y_true.flatten(), y_pred.flatten()),
        'MSE': mean_squared_error(y_true.flatten(), y_pred.flatten()),
        'R²': r2_score(y_true.flatten(), y_pred.flatten())
    }

# ========================= Training Loop =========================
def train(rank, world_size, file_path):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    dataset = WeatherDataset(file_path)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(dataset, batch_size=4, sampler=sampler)

    model = STConvS2S().to(rank)

    if rank == 0:
        # Print model summary before wrapping with DDP
        dummy_input = torch.zeros(4, 5, dataset.data.shape[1], dataset.data.shape[2]).to(rank)
        print("\n[Model Summary]")
        summary(model, input_data=dummy_input, col_names=["input_size", "output_size", "num_params", "params_percent"])

    model = DDP(model, device_ids=[rank])

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    start_time = time.time()
    model.train()
    for epoch in range(5):
        total_loss = 0
        for x, y in dataloader:
            x, y = x.to(rank), y.to(rank)
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            if torch.isnan(loss):
                print(f"[Rank {rank}] NaN loss detected. Skipping batch.")
                continue
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(dataloader)
        print(f"[Rank {rank}] Epoch {epoch+1}, Loss: {avg_loss:.4f}")

    training_time = time.time() - start_time
    print(f"[Rank {rank}] Training completed in {training_time:.2f} seconds")

    # Evaluation
    model.eval()
    all_preds, all_trues = [], []
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(rank), y.to(rank)
            pred = model(x)
            all_preds.append(pred)
            all_trues.append(y)
    y_pred = torch.cat(all_preds)
    y_true = torch.cat(all_trues)
    metrics = compute_metrics(y_true, y_pred)
    if rank == 0:
        print(f"[Rank {rank}] Metrics:", metrics)
        # Plotting
        mean_true = y_true.mean(dim=(0, 1)).cpu()
        mean_pred = y_pred.mean(dim=(0, 1)).cpu()
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        axs[0].imshow(mean_true, cmap='coolwarm'); axs[0].set_title("True")
        axs[1].imshow(mean_pred, cmap='coolwarm'); axs[1].set_title("Predicted")
        plt.tight_layout()
        plt.savefig("comparison_map.png")
        print("[Rank 0] Saved comparison_map.png")

    dist.destroy_process_group()

# ========================= Main Script =========================
if __name__ == '_main_':
    file_path = '/home/hemant/Desktop/DATASET/temperature_1/p1_Tmax_Summer_rcp45_mean_v1.0.nc'
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"{file_path} not found. Please check the dataset path.")
    world_size = torch.cuda.device_count()
    print(f"Detected {world_size} GPU(s). Launching training...")
    mp.spawn(train, args=(world_size, file_path), nprocs=world_size)