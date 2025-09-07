import os, glob, time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torchinfo import summary  # ✅ Added for model summary

# -------------------- Dataset Loader --------------------
class WeatherDataset(Dataset):
    def _init_(self, folder, input_len=5, output_len=5):
        self.files = sorted(glob.glob(os.path.join(folder, '*.nc')))
        self.data = []

        for f in self.files:
            ds = xr.open_dataset(f)
            var_name = 'precipitation' if 'precipitation' in ds else list(ds.data_vars)[0]
            arr = ds[var_name].values
            arr = np.nan_to_num(arr, nan=0.0)

            # Fix shape to (T, H, W)
            if arr.ndim == 5:  # (B, T, H, W, C)
                if arr.shape[-1] == 1:
                    arr = arr[..., 0]
                arr = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
            elif arr.ndim == 4:  # (T, C, H, W)
                if arr.shape[1] == 1:
                    arr = arr[:, 0]
                else:
                    arr = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
            elif arr.ndim == 3:
                pass
            elif arr.ndim == 2:
                arr = arr[np.newaxis, ...]
            else:
                raise ValueError(f"Unsupported shape {arr.shape} in file: {f}")

            self.data.append(arr)

        self.data = np.concatenate(self.data, axis=0)
        self.input_len = input_len
        self.output_len = output_len

    def _len_(self):
        return len(self.data) - self.input_len - self.output_len

    def _getitem_(self, idx):
        X = self.data[idx:idx+self.input_len]
        Y = self.data[idx+self.input_len:idx+self.input_len+self.output_len]
        return torch.tensor(X[np.newaxis], dtype=torch.float32), torch.tensor(Y[np.newaxis], dtype=torch.float32)

# -------------------- Model Blocks --------------------
class TemporalBlock(nn.Module):
    def _init_(self, in_channels, out_channels, kernel=3):
        super()._init_()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=(kernel,1,1), padding=(kernel - 1,0,0)),
            nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(0.01)
        )
    def forward(self, x): return self.block(x)

class SpatialBlock(nn.Module):
    def _init_(self, in_channels, out_channels, kernel=3):
        super()._init_()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=(1,kernel,kernel), padding=(0,kernel//2,kernel//2)),
            nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(0.01)
        )
    def forward(self, x): return self.block(x)

class TemporalGeneratorBlock(nn.Module):
    def _init_(self, in_channels, out_channels, up_factor=1):
        super()._init_()
        self.block = nn.Sequential(
            nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(up_factor,1,1), stride=(up_factor,1,1)),
            nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(0.01)
        )
    def forward(self, x): return self.block(x)

# -------------------- Full Model --------------------
class ParallelSTConvS2S(nn.Module):
    def _init_(self, in_channels, hidden, out_channels, up_factor):
        super()._init_()
        self.temp = TemporalBlock(in_channels, hidden)
        self.spat = SpatialBlock(in_channels, hidden)
        self.gen = TemporalGeneratorBlock(hidden*2, out_channels, up_factor)

    def forward(self, x):
        t = self.temp(x)
        s = self.spat(x)
        min_t = min(t.shape[2], s.shape[2])
        fused = torch.cat([t[:, :, :min_t], s[:, :, :min_t]], dim=1)
        return self.gen(fused)

# -------------------- Metrics --------------------
def compute_metrics(y_true, y_pred):
    yt = y_true.cpu().numpy().flatten()
    yp = y_pred.cpu().detach().numpy().flatten()
    return {
        "RMSE": np.sqrt(mean_squared_error(yt, yp)),
        "MAE": mean_absolute_error(yt, yp),
        "MSE": mean_squared_error(yt, yp),
        "R2": r2_score(yt, yp),
    }

# -------------------- Training --------------------
def train_model(data_path, input_len=5, output_len=5, epochs=20, batch_size=16, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = WeatherDataset(data_path, input_len, output_len)

    train_len = int(0.7 * len(ds))
    val_len = int(0.15 * len(ds))
    test_len = len(ds) - train_len - val_len
    train_ds, val_ds, test_ds = random_split(ds, [train_len, val_len, test_len])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=1)

    model = ParallelSTConvS2S(1, 16, 1, up_factor=output_len // input_len).to(device)

    # -------------------- Model Summary --------------------
    print("\n[MODEL SUMMARY]")
    dummy_input = torch.zeros((batch_size, 1, input_len, 64, 64)).to(device)
    summary(model, input_data=dummy_input, col_names=["input_size", "output_size", "num_params"])

    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_losses, val_losses = [], []
    start = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = loss_fn(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_losses.append(total_loss / len(train_loader))
 
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_loss += loss_fn(pred, y).item()
        val_losses.append(val_loss / len(val_loader))

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_losses[-1]:.4f}")

    duration = time.time() - start

    # Evaluation
    model.eval()
    mse_total, mae_total, rmse_total, r2_total = 0.0, 0.0, 0.0, 0.0
    count = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            m = compute_metrics(y, pred)
            mse_total += m["MSE"]
            mae_total += m["MAE"]
            rmse_total += m["RMSE"]
            r2_total += m["R2"]
            count += 1

    metrics = {
        "MSE": mse_total / count,
        "MAE": mae_total / count,
        "RMSE": rmse_total / count,
        "R2": r2_total / count,
    }

    print("\n[Evaluation Metrics]")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print(f"Training time: {duration:.2f} seconds")

    # Plot training curve
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig("loss_plot.png")
    plt.close()

# -------------------- Run --------------------
if __name__ == "_main_":
    DATA_DIR = r"/home/hemant/Desktop/DATASET/chirps"
    train_model(DATA_DIR)