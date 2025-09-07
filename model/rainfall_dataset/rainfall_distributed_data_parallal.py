import os
import glob
import time
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
import numpy as np
import xarray as xr
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# ---------------------------
# CONFIGURATION
# ---------------------------
SEQ_IN = 3
SEQ_OUT = 2
BATCH_SIZE = 2
EPOCHS = 30
LEARNING_RATE = 1e-3
SELECTED_VAR = 'precipitation'
DATA_FOLDER = "/media/hemant/HEMANT/DATASET/rainfall_30"

# ---------------------------
# Dataset
# ---------------------------
class WeatherDataset(Dataset):
    def _init_(self, data):
        self.data = data
        self.samples = self.create_sequences()

    def create_sequences(self):
        samples = []
        for i in range(self.data.shape[0] - (SEQ_IN + SEQ_OUT)):
            x = self.data[i:i+SEQ_IN]
            y = self.data[i+SEQ_IN:i+SEQ_IN+SEQ_OUT]
            samples.append((x, y))
        return samples

    def _len_(self):
        return len(self.samples)

    def _getitem_(self, idx):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

# ---------------------------
# STConvS2S Model
# ---------------------------
class TemporalBlock(nn.Module):
    def _init_(self, in_channels, out_channels, kernel_size):
        super()._init_()
        self.conv = nn.Conv3d(in_channels, out_channels, (kernel_size, 1, 1), padding=(kernel_size-1, 0, 0))
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.LeakyReLU(0.01)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class SpatialBlock(nn.Module):
    def _init_(self, in_channels, out_channels, kernel_size):
        super()._init_()
        self.conv = nn.Conv3d(in_channels, out_channels, (1, kernel_size, kernel_size), padding=(0, kernel_size//2, kernel_size//2))
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.LeakyReLU(0.01)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class STConvS2S(nn.Module):
    def _init_(self, in_channels=1, hidden_channels=8, kernel_size=3):
        super()._init_()
        self.temp1 = TemporalBlock(in_channels, hidden_channels, kernel_size)
        self.spat1 = SpatialBlock(hidden_channels, hidden_channels, kernel_size)
        self.temp2 = TemporalBlock(hidden_channels, hidden_channels, kernel_size)
        self.spat2 = SpatialBlock(hidden_channels, hidden_channels, kernel_size)
        self.final = nn.Conv3d(hidden_channels, 1, (1, 1, 1))

    def forward(self, x):
        x = self.temp1(x)
        x = self.spat1(x)
        x = self.temp2(x)
        x = self.spat2(x)
        return self.final(x)

# ---------------------------
# DDP Training Loop
# ---------------------------
def train(rank, world_size):
    dist.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=rank)
    torch.cuda.set_device(rank)

    files = sorted(glob.glob(os.path.join(DATA_FOLDER, '*.nc')))
    ds = xr.open_mfdataset(files, combine='by_coords')
    data = ds[SELECTED_VAR].values
    data = np.nan_to_num(data)
    data = (data - data.mean()) / data.std()
    data = data[..., np.newaxis]
    data = data.transpose(0, 3, 1, 2)  # (T, C, H, W)

    dataset = WeatherDataset(data)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank)
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=train_sampler)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, sampler=val_sampler)

    model = STConvS2S().to(rank)
    model = DDP(model, device_ids=[rank])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    loss_history = []
    if rank == 0:
        print("🚀 Training started...")
        start_time = time.time()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        train_sampler.set_epoch(epoch)
        for X, Y in train_loader:
            X = X.permute(0, 2, 1, 3, 4).to(rank)
            Y = Y.permute(0, 2, 1, 3, 4).to(rank)

            optimizer.zero_grad()
            out = model(X)
            min_t = min(out.shape[2], Y.shape[2])
            loss = criterion(out[:, :, :min_t], Y[:, :, :min_t])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        if rank == 0:
            loss_history.append(avg_loss)
            print(f"📉 Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f}")

    dist.barrier()  # Sync all processes

    if rank == 0:
        end_time = time.time()
        print("✅ Training completed. ⏱ Time: %.2f seconds" % (end_time - start_time))

        # Evaluation
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for X, Y in val_loader:
                X = X.permute(0, 2, 1, 3, 4).to(rank)
                Y = Y.permute(0, 2, 1, 3, 4).to(rank)
                out = model(X)

                min_t = min(out.shape[2], Y.shape[2])
                y_true.append(Y[:, :, :min_t].cpu().numpy())
                y_pred.append(out[:, :, :min_t].cpu().numpy())

        y_true_np = np.concatenate(y_true).flatten()
        y_pred_np = np.concatenate(y_pred).flatten()

        rmse = np.sqrt(mean_squared_error(y_true_np, y_pred_np))
        mse = mean_squared_error(y_true_np, y_pred_np)
        mae = mean_absolute_error(y_true_np, y_pred_np)
        r2 = r2_score(y_true_np, y_pred_np)

        print(f"\n📊 Evaluation Metrics:")
        print(f"✅ RMSE: {rmse:.4f}")
        print(f"✅ MSE : {mse:.4f}")
        print(f"✅ MAE : {mae:.4f}")
        print(f"✅ R²  : {r2:.4f}")

        # Plot Loss Curve
        plt.figure()
        plt.plot(loss_history, label='Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.title('Training Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig("ddp_loss_curve.png")
        plt.show()

        # Plot Evaluation Metrics
        plt.figure()
        plt.bar(['RMSE', 'MSE', 'MAE', 'R²'], [rmse, mse, mae, r2], color='orange')
        plt.title("Evaluation Metrics")
        plt.savefig("ddp_eval_metrics.png")
        plt.show()

        # Mean Precipitation Maps
        y_true_map = np.concatenate(y_true).reshape(-1, SEQ_OUT, 1, data.shape[2], data.shape[3])
        y_pred_map = np.concatenate(y_pred).reshape(-1, SEQ_OUT, 1, data.shape[2], data.shape[3])
        mean_true = y_true_map.mean(axis=(0, 1)).squeeze()
        mean_pred = y_pred_map.mean(axis=(0, 1)).squeeze()

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].imshow(mean_true, cmap='Blues')
        axes[0].set_title("Mean True Precipitation")
        axes[1].imshow(mean_pred, cmap='Oranges')
        axes[1].set_title("Mean Predicted Precipitation")
        plt.tight_layout()
        plt.savefig("ddp_mean_precip_comparison.png")
        plt.show()

    dist.destroy_process_group()

# ---------------------------
# Entry Point
# ---------------------------
def main():
    world_size = torch.cuda.device_count()
    mp.spawn(train, args=(world_size,), nprocs=world_size, join=True)

if __name__== '_main_':
    main()