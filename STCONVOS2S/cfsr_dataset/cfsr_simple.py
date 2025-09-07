import os, time, glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import xarray as xr
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# -------------------- Config --------------------
DATA_DIR = 'd:\DATASET\cfsr'  # Folder with multiple .nc files
INPUT_LEN = 5
OUTPUT_LEN = 5
BATCH_SIZE = 4
EPOCHS = 20
LR = 0.0005
MAX_TIMESTEPS_PER_FILE = 500
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# -------------------- Dataset --------------------
class RainfallDataset(Dataset):
    def _init_(self, folder, input_len=5, output_len=5):
        print(f"[Data] Loading from: {folder}")
        self.data = []
        nc_files = sorted(glob.glob(os.path.join(folder, "*.nc")))
        print(f"  → Found {len(nc_files)} .nc files")

        for file in nc_files:
            try:
                print(f"  → Reading: {file}")
                ds = xr.open_dataset(file, decode_times=False)

                valid_vars = [v for v in ds.data_vars if len(ds[v].shape) == 3]
                if not valid_vars:
                    print(f"    [SKIP] No 3D variables (time, lat, lon) found in {file}")
                    continue

                var_name = valid_vars[0]
                print(f"    [Using variable] {var_name}")
                arr = ds[var_name].values.astype(np.float32)
                arr = np.nan_to_num(arr)
                arr = arr[:MAX_TIMESTEPS_PER_FILE]
                self.data.append(arr)
            except Exception as e:
                print(f"[WARN] Skipped {file} due to error: {e}")
                continue

        if len(self.data) == 0:
            raise RuntimeError("No valid .nc data loaded!")

        self.data = np.concatenate(self.data, axis=0)
        print(f"[Data] Combined shape: {self.data.shape}")
        self.input_len = input_len
        self.output_len = output_len

    def _len_(self):
        return self.data.shape[0] - self.input_len - self.output_len

    def _getitem_(self, idx):
        x = self.data[idx:idx + self.input_len]
        y = self.data[idx + self.input_len:idx + self.input_len + self.output_len]
        return torch.tensor(x[None], dtype=torch.float32), torch.tensor(y[None], dtype=torch.float32)

# -------------------- STConvS2S Model --------------------
class TemporalReversedBlock(nn.Module):
    def _init_(self, in_ch, out_ch, kernel_size, num_layers):
        super()._init_()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(in_ch if i == 0 else out_ch, out_ch, (kernel_size, 1, 1), padding=(kernel_size // 2, 0, 0)),
                nn.BatchNorm3d(out_ch),
                nn.LeakyReLU(0.01)
            ) for i in range(num_layers)
        ])

    def forward(self, x):
        x = torch.flip(x, dims=[2])
        for layer in self.layers:
            x = layer(x)
        return torch.flip(x, dims=[2])

class SpatialBlock(nn.Module):
    def _init_(self, in_ch, out_ch, kernel_size, num_layers):
        super()._init_()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(in_ch if i == 0 else out_ch, out_ch, (1, kernel_size, kernel_size),
                          padding=(0, kernel_size // 2, kernel_size // 2)),
                nn.BatchNorm3d(out_ch),
                nn.LeakyReLU(0.01)
            ) for i in range(num_layers)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class STConvS2S_R(nn.Module):
    def _init_(self, in_ch=1, base_ch=32, kernel=3, T_in=5, T_out=5):
        super()._init_()
        self.temporal = TemporalReversedBlock(in_ch, base_ch, kernel, 3)
        self.spatial = SpatialBlock(base_ch, base_ch, kernel, 3)
        self.generator = nn.Conv3d(base_ch, 1, (1, 1, 1))
        self.T_out = T_out

    def forward(self, x):
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.generator(x)
        return x[:, :, -self.T_out:]

# -------------------- Metrics --------------------
def compute_metrics(y_true, y_pred):
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    mse = mean_squared_error(y_true, y_pred)
    r2_raw = r2_score(y_true, y_pred)
    r2 = max(0.0, r2_raw)  # Clamp
    if r2_raw < 0:
        print(f"[WARNING] R² was negative ({r2_raw:.4f}) → clamped to 0.0")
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
        plt.imshow(y_true[i], cmap='Blues')
        plt.title(f'True T{i+1}')
        plt.subplot(1, 2, 2)
        plt.imshow(y_pred[i], cmap='Oranges')
        plt.title(f'Pred T{i+1}')
        plt.suptitle(f'Epoch {epoch}')
        plt.tight_layout()
        plt.savefig(f'predicted_epoch{epoch}_T{i+1}.png')
        plt.close()

# -------------------- Training --------------------
print("[Data] Loading...")
dataset = RainfallDataset(DATA_DIR, INPUT_LEN, OUTPUT_LEN)
if len(dataset) < 1:
    raise RuntimeError("Not enough data to train. Try smaller input/output length.")

train_len = int(0.8 * len(dataset))
train_ds, val_ds = random_split(dataset, [train_len, len(dataset) - train_len])
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=1)

print("[Model] Initializing...")
model = STConvS2S_R(T_in=INPUT_LEN, T_out=OUTPUT_LEN).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR)
criterion = nn.MSELoss()

print("[Training] Starting...")
start_time = time.time()
train_losses = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0
    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    avg_loss = running_loss / len(train_loader)
    train_losses.append(avg_loss)
    print(f"[Epoch {epoch}] Loss: {avg_loss:.4f}")

# -------------------- Evaluation --------------------
print("[Evaluation] Running...")
model.eval()
y_true_list, y_pred_list = [], []

with torch.no_grad():
    for x, y in val_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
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

# Emphasize final R² score
print(f"\n[INFO] Final R² Score: {metrics['R2']:.4f}")

print(f"\nTraining Time: {(time.time() - start_time)/60:.2f} minutes")

# -------------------- Plot Loss --------------------
plt.plot(train_losses)
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training Loss Curve")
plt.grid(True)
plt.savefig("loss_curve.png")
plt.close()