import os
import glob
import time
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torchinfo import summary
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ----------------- Dataset Class -----------------
class RainfallDataset(Dataset):
    def _init_(self, path, input_len=5, output_len=5):
        self.samples = []
        self.input_len = input_len
        self.output_len = output_len
        self.var_name = "precip"

        for file in sorted(glob.glob(os.path.join(path, "*.nc"))):
            ds = xr.open_dataset(file)
            if self.var_name not in ds:
                continue
            data = np.nan_to_num(ds[self.var_name].values)
            if data.ndim != 3:
                continue
            total_possible = data.shape[0] - input_len - output_len
            if total_possible <= 0:
                continue
            for i in range(total_possible):
                x = data[i:i + input_len]
                y = data[i + input_len:i + input_len + output_len]
                self.samples.append((x, y))

    def _len_(self):
        return len(self.samples)

    def _getitem_(self, idx):
        x, y = self.samples[idx]
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(1).permute(1, 0, 2, 3)
        y = torch.tensor(y, dtype=torch.float32).unsqueeze(1).permute(1, 0, 2, 3)
        return x, y

# ----------------- Model Definition -----------------
class TemporalBlock(nn.Module):
    def _init_(self, in_ch, out_ch, k):
        super()._init_()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=(k,1,1), padding=(k-1,0,0))
        self.bn = nn.BatchNorm3d(out_ch)
        self.act = nn.LeakyReLU(0.01)

    def forward(self, x):
        x = self.conv(x)
        return self.act(self.bn(x[:, :, :-self.conv.padding[0], :, :]))

class SpatialBlock(nn.Module):
    def _init_(self, ch, k):
        super()._init_()
        pad = k // 2
        self.conv = nn.Conv3d(ch, ch, kernel_size=(1,k,k), padding=(0,pad,pad))
        self.bn = nn.BatchNorm3d(ch)
        self.act = nn.LeakyReLU(0.01)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class TemporalGenBlock(nn.Module):
    def _init_(self, ch, in_len, out_len):
        super()._init_()
        self.out_len = out_len
        self.tconv = nn.ConvTranspose3d(ch, ch, kernel_size=(2,1,1), stride=(2,1,1))

    def forward(self, x):
        while x.shape[2] < self.out_len:
            x = self.tconv(x)
        return x[:, :, :self.out_len]

class STConvS2S(nn.Module):
    def _init_(self, in_ch=1, ch=32, k=3, in_len=5, out_len=5):
        super()._init_()
        self.temporal = TemporalBlock(in_ch, ch, k)
        self.spatial = SpatialBlock(ch, k)
        self.generator = TemporalGenBlock(ch, in_len, out_len)
        self.final = nn.Conv3d(ch, 1, kernel_size=1)

    def forward(self, x):
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.generator(x)
        return self.final(x)

# ----------------- Evaluation -----------------
def evaluate(y_true, y_pred):
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mse, rmse, mae, r2

# ----------------- Training -----------------
def train(rank, world_size):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    data_path = "/home/hemant/Desktop/DATASET/chirps"
    input_len = 5
    output_len = 5
    batch_size = 8
    epochs = 20

    dataset = RainfallDataset(data_path, input_len, output_len)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)

    if len(loader) == 0:
        print(f"[Rank {rank}] Empty DataLoader. Exiting.")
        return

    model = STConvS2S(in_len=input_len, out_len=output_len).to(rank)

    if rank == 0:
        dummy_input = torch.randn(batch_size, 1, input_len, 64, 64).to(rank)
        print("\n[Model Summary]")
        summary(model, input_data=dummy_input)

    model = DDP(model, device_ids=[rank], find_unused_parameters=True)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    if rank == 0:
        print("[Training Started]")
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        sampler.set_epoch(epoch)
        total_loss = 0
        for x, y in loader:
            x, y = x.to(rank), y.to(rank)
            pred = model(x)
            loss = loss_fn(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if rank == 0:
            print(f"Epoch {epoch+1}/{epochs} Loss: {total_loss / len(loader):.4f}")

    if rank == 0:
        print(f"Training Time: {time.time() - start_time:.2f} seconds")

        # Evaluation on full dataset
        model.eval()
        test_loader = DataLoader(dataset, batch_size=1)
        y_true, y_pred = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(rank)
                pred = model(x).cpu().numpy()
                y_true.append(y.numpy())
                y_pred.append(pred)

        y_true = np.concatenate(y_true)
        y_pred = np.concatenate(y_pred)
        mse, rmse, mae, r2 = evaluate(y_true, y_pred)
        print(f"\nTest Metrics:\nMSE: {mse:.4f}\nRMSE: {rmse:.4f}\nMAE: {mae:.4f}\nR²: {r2:.4f}")

        # Plot example predictions
        pred_map = np.squeeze(y_pred[0][0])
        true_map = np.squeeze(y_true[0][0])
        for t in range(pred_map.shape[0]):
            fig, axs = plt.subplots(1, 2, figsize=(10, 4))
            axs[0].imshow(true_map[t], cmap='Blues')
            axs[0].set_title(f"True - t+{t+1}")
            axs[1].imshow(pred_map[t], cmap='Oranges')
            axs[1].set_title(f"Predicted - t+{t+1}")
            plt.suptitle(f"Time Step t+{t+1}")
            plt.tight_layout()
            plt.show()

    dist.destroy_process_group()

# ----------------- Main -----------------
if __name__ == "_main_":
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29501"
    world_size = torch.cuda.device_count()
    mp.spawn(train, args=(world_size,), nprocs=world_size, join=True)