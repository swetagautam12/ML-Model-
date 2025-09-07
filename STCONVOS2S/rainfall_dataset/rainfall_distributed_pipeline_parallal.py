import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
import numpy as np
import xarray as xr
import glob
import time
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from fairscale.nn.pipe import Pipe
from fairscale.nn.pipe.balance import balance_by_time

# -----------------------------
# CONFIGURATION
# -----------------------------
SEQ_IN = 10
SEQ_OUT = 5
BATCH_SIZE = 4
EPOCHS = 3
DATA_DIR = "/media/hemant/HEMANT/DATASET/rainfall_30"
VAR_NAME = "precipitation"

# -----------------------------
# DDP UTILS
# -----------------------------
def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

# -----------------------------
# Custom Dataset
# -----------------------------
class RainfallDataset(Dataset):
    def _init_(self, files, seq_in, seq_out):
        self.data = []
        for file in files:
            ds = xr.open_dataset(file)
            arr = ds[VAR_NAME].values
            if np.isnan(arr).any():
                arr = np.nan_to_num(arr, nan=0.0)
            self.data.append(arr)
        self.data = np.concatenate(self.data, axis=0)  # concatenate over time
        self.seq_in = seq_in
        self.seq_out = seq_out

    def _len_(self):
        return len(self.data) - self.seq_in - self.seq_out

    def _getitem_(self, idx):
        x = self.data[idx:idx+self.seq_in]
        y = self.data[idx+self.seq_in:idx+self.seq_in+self.seq_out]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

# -----------------------------
# Main Training Function
# -----------------------------
def run(rank, world_size):
    setup(rank, world_size)

    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.nc")))
    dataset = RainfallDataset(files, SEQ_IN, SEQ_OUT)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Define model layers
    layers = nn.Sequential(
        nn.Conv2d(SEQ_IN, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, SEQ_OUT, kernel_size=3, padding=1)
    ).to(rank)

    # Dummy input
    dummy_input = torch.empty(BATCH_SIZE, SEQ_IN, 180, 360)

    # Use balance_by_time to partition layers
    partitions = balance_by_time(layers, dummy_input, world_size)

    # Wrap into Pipe
    model = Pipe(layers, chunks=1, balance=partitions, style="pytorch").to(rank)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    model.train()
    start_time = time.time()
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(rank)
            yb = yb.to(rank)
            xb = xb.permute(0, 1, 2, 3)  # [B, T, H, W]

            optimizer.zero_grad()
            output = model(xb)
            loss = loss_fn(output.local_value(), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        print(f"[Rank {rank}] Epoch {epoch+1}, Loss: {epoch_loss:.4f}")

    cleanup()
    print(f"[Rank {rank}] Training completed in {time.time() - start_time:.2f} seconds")

# -----------------------------
# MAIN
# -----------------------------
if __name__ == '_main_':
    world_size = 1  # ✅ Run only on 1 GPU
    mp.spawn(run, args=(world_size,), nprocs=world_size)