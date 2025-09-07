import os, time, glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import xarray as xr
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, random_split
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import torch.multiprocessing as mp
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ------------------ Config ------------------
DATA_DIR = '/media/hemant/HEMANT/DATASET/cfsr'
INPUT_LEN, OUTPUT_LEN = 5, 5
BATCH_SIZE, EPOCHS, LR = 4, 20, 0.0005
MAX_TIMESTEPS_PER_FILE = 500

# ------------------ Dataset ------------------
class RainfallDataset(Dataset):
    def _init_(self, folder, input_len=5, output_len=5):
        self.data = []
        nc_files = sorted(glob.glob(os.path.join(folder, "*.nc")))
        for file in nc_files:
            try:
                ds = xr.open_dataset(file, decode_times=False)
                var_name = [v for v in ds.data_vars if len(ds[v].shape) == 3][0]
                arr = ds[var_name].values.astype(np.float32)
                arr = np.nan_to_num(arr)[:MAX_TIMESTEPS_PER_FILE]
                self.data.append(arr)
            except:
                continue
        self.data = np.concatenate(self.data, axis=0)
        self.input_len = input_len
        self.output_len = output_len

    def _len_(self):
        return self.data.shape[0] - self.input_len - self.output_len

    def _getitem_(self, idx):
        x = self.data[idx:idx + self.input_len]
        y = self.data[idx + self.input_len:idx + self.input_len + self.output_len]
        return torch.tensor(x[None]), torch.tensor(y[None])

# ------------------ Model ------------------
class TemporalReversedBlock(nn.Module):
    def _init_(self, in_ch, out_ch, k, layers):
        super()._init_()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(in_ch if i==0 else out_ch, out_ch, (k,1,1), padding=(k//2,0,0)),
                nn.BatchNorm3d(out_ch),
                nn.LeakyReLU(0.01)
            ) for i in range(layers)
        ])

    def forward(self, x):
        x = torch.flip(x, [2])
        for layer in self.layers: x = layer(x)
        return torch.flip(x, [2])

class SpatialBlock(nn.Module):
    def _init_(self, in_ch, out_ch, k, layers):
        super()._init_()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(in_ch if i==0 else out_ch, out_ch, (1,k,k), padding=(0,k//2,k//2)),
                nn.BatchNorm3d(out_ch),
                nn.LeakyReLU(0.01)
            ) for i in range(layers)
        ])

    def forward(self, x):
        for layer in self.layers: x = layer(x)
        return x

class STConvS2S_R(nn.Module):
    def _init_(self, in_ch=1, base_ch=32, kernel=3, T_in=5, T_out=5):
        super()._init_()
        self.temporal = TemporalReversedBlock(in_ch, base_ch, kernel, 3)
        self.spatial = SpatialBlock(base_ch, base_ch, kernel, 3)
        self.generator = nn.Conv3d(base_ch, 1, (1,1,1))
        self.T_out = T_out

    def forward(self, x):
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.generator(x)
        return x[:, :, -self.T_out:]

# ------------------ Metrics ------------------
def compute_metrics(y_true, y_pred):
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    mse = mean_squared_error(y_true, y_pred)
    r2 = max(0.0, r2_score(y_true, y_pred))
    return {
        'RMSE': np.sqrt(mse),
        'MSE': mse,
        'MAE': mean_absolute_error(y_true, y_pred),
        'R2': r2
    }

def plot_prediction(y_true, y_pred, epoch):
    y_true = y_true.squeeze()
    y_pred = y_pred.squeeze()
    for i in range(min(3, y_true.shape[0])):
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.imshow(y_true[i], cmap='Blues'); plt.title(f'True T{i+1}')
        plt.subplot(1, 2, 2)
        plt.imshow(y_pred[i], cmap='Oranges'); plt.title(f'Pred T{i+1}')
        plt.suptitle(f'Epoch {epoch}')
        plt.tight_layout()
        plt.savefig(f'epoch{epoch}_T{i+1}.png'); plt.close()

# ------------------ DDP Setup ------------------
def ddp_setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

# ------------------ Main Training ------------------
def train(rank, world_size):
    ddp_setup(rank, world_size)
    device = torch.device(f'cuda:{rank}')
    dataset = RainfallDataset(DATA_DIR, INPUT_LEN, OUTPUT_LEN)
    train_len = int(0.8 * len(dataset))
    train_ds, val_ds = random_split(dataset, [train_len, len(dataset) - train_len])
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_ds, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=train_sampler)
    val_loader = DataLoader(val_ds, batch_size=1)

    model = STConvS2S_R(T_in=INPUT_LEN, T_out=OUTPUT_LEN).to(device)
    model = DDP(model, device_ids=[rank])
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    train_losses = []
    if rank == 0: print("[Training] Starting..."); start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train(); running_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_loss = running_loss / len(train_loader)
        train_losses.append(avg_loss)
        if rank == 0:
            print(f"[Epoch {epoch}] Loss: {avg_loss:.4f}")

    if rank == 0:
        model.eval()
        y_true_list, y_pred_list = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                y_true_list.append(y.cpu().numpy())
                y_pred_list.append(pred.cpu().numpy())
                plot_prediction(y.cpu().numpy(), pred.cpu().numpy(), epoch)

        y_true_all = np.concatenate(y_true_list, axis=0)
        y_pred_all = np.concatenate(y_pred_list, axis=0)
        metrics = compute_metrics(y_true_all, y_pred_all)
        print("\n--- Final Evaluation Metrics ---")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")
        print(f"\nTraining Time: {(time.time() - start_time)/60:.2f} minutes")

        plt.figure(figsize=(10, 4))
        plt.plot(train_losses, label='MSE Loss')
        plt.xlabel("Epoch"); plt.ylabel("Loss")
        plt.title("Training Loss")
        plt.legend(); plt.grid(True)
        plt.savefig("ddp_loss_curve.png"); plt.close()

if __name__ == "_main_":
    world_size = torch.cuda.device_count()
    mp.spawn(train, args=(world_size,), nprocs=world_size)