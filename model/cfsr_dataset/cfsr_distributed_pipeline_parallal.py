import os, glob, time
import torch
import torch.nn as nn
import torch.optim as optim
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from fairscale.nn.pipe import Pipe

# ------------------- Config -------------------
DATA_DIR = r'd:\DATASET\cfsr'
INPUT_LEN = 5
OUTPUT_LEN = 5
BATCH_SIZE = 4
EPOCHS = 20
LR = 0.0005
MAX_TIMESTEPS_PER_FILE = 500
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------- Dataset -------------------
class RainfallDataset(Dataset):
    def _init_(self, folder):
        self.data = []
        files = sorted(glob.glob(os.path.join(folder, "*.nc")))
        for file in files:
            try:
                ds = xr.open_dataset(file, decode_times=False)
                valid_vars = [v for v in ds.data_vars if len(ds[v].shape) == 3]
                if not valid_vars:
                    continue
                arr = ds[valid_vars[0]].values.astype(np.float32)
                arr = np.nan_to_num(arr)[:MAX_TIMESTEPS_PER_FILE]
                self.data.append(arr)
            except Exception as e:
                print(f"[WARN] Skipped {file} due to error: {e}")
                continue
        self.data = np.concatenate(self.data, axis=0)

    def _len_(self):
        return self.data.shape[0] - INPUT_LEN - OUTPUT_LEN

    def _getitem_(self, idx):
        x = self.data[idx:idx + INPUT_LEN]
        y = self.data[idx + INPUT_LEN:idx + INPUT_LEN + OUTPUT_LEN]
        return torch.tensor(x[None], dtype=torch.float32), torch.tensor(y[None], dtype=torch.float32)

# ------------------- Model Blocks -------------------
class TemporalReversedBlock(nn.Module):
    def _init_(self, in_ch, out_ch, k, layers):
        super()._init_()
        self.layers = nn.Sequential(*[
            nn.Sequential(
                nn.Conv3d(in_ch if i == 0 else out_ch, out_ch, (k, 1, 1), padding=(k // 2, 0, 0)),
                nn.BatchNorm3d(out_ch),
                nn.LeakyReLU(0.01)
            ) for i in range(layers)
        ])

    def forward(self, x):
        x = torch.flip(x, dims=[2])
        x = self.layers(x)
        return torch.flip(x, dims=[2])

class SpatialBlock(nn.Module):
    def _init_(self, in_ch, out_ch, k, layers):
        super()._init_()
        self.layers = nn.Sequential(*[
            nn.Sequential(
                nn.Conv3d(in_ch if i == 0 else out_ch, out_ch, (1, k, k), padding=(0, k // 2, k // 2)),
                nn.BatchNorm3d(out_ch),
                nn.LeakyReLU(0.01)
            ) for i in range(layers)
        ])

    def forward(self, x):
        return self.layers(x)

# ------------------- Metrics -------------------
def compute_metrics(y_true, y_pred):
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    mse = mean_squared_error(y_true, y_pred)
    return {
        'RMSE': np.sqrt(mse),
        'MSE': mse,
        'MAE': mean_absolute_error(y_true, y_pred),
        'R2': max(0.0, r2_score(y_true, y_pred))
    }

def plot_prediction(y_true, y_pred, epoch):
    y_true = y_true.squeeze()
    y_pred = y_pred.squeeze()
    for i in range(min(3, y_true.shape[0])):
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.imshow(y_true[i], cmap='Blues')
        plt.title(f"True T{i + 1}")
        plt.subplot(1, 2, 2)
        plt.imshow(y_pred[i], cmap='Oranges')
        plt.title(f"Pred T{i + 1}")
        plt.suptitle(f"Epoch {epoch}")
        plt.tight_layout()
        plt.savefig(f"predicted_epoch{epoch}_T{i + 1}.png")
        plt.close()

# ------------------- Training -------------------
def train():
    print("[Data] Loading...")
    dataset = RainfallDataset(DATA_DIR)
    train_len = int(0.8 * len(dataset))
    train_ds, val_ds = random_split(dataset, [train_len, len(dataset) - train_len])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1)

    print("[Model] Building pipeline...")
    model = nn.Sequential(
        TemporalReversedBlock(1, 32, 3, 3),
        SpatialBlock(32, 32, 3, 3),
        nn.Conv3d(32, 1, (1, 1, 1))
    )

    # 🧠 Simulate DPP with 3 stages on 1 GPU
    model = Pipe(model, balance=[1, 1, 1], devices=[DEVICE, DEVICE, DEVICE])

    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    train_losses = []
    start_time = time.time()

    print("[Training] Starting...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x)  # ✅ No .local_value()!
            loss = criterion(pred[:, :, -OUTPUT_LEN:], y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"[Epoch {epoch}] Loss: {avg_loss:.4f}")

    # ------------------ Evaluation ------------------
    print("[Evaluation] Running...")
    model.eval()
    y_true_list, y_pred_list = [], []

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x)  # ✅ No .local_value()!
            y_true_list.append(y.cpu().numpy())
            y_pred_list.append(pred[:, :, -OUTPUT_LEN:].cpu().numpy())
            plot_prediction(y.cpu().numpy(), pred.cpu().numpy(), epoch)

    y_true_all = np.concatenate(y_true_list, axis=0)
    y_pred_all = np.concatenate(y_pred_list, axis=0)
    metrics = compute_metrics(y_true_all, y_pred_all)

    print("\n--- Final Evaluation Metrics ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print(f"\nTraining Time: {(time.time() - start_time) / 60:.2f} minutes")

    # ------------------ Plots ------------------
    plt.plot(train_losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.grid(True)
    plt.savefig("loss_curve.png")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.bar(metrics.keys(), metrics.values(), color='skyblue')
    plt.title("Evaluation Metrics")
    plt.tight_layout()
    plt.savefig("metrics_summary.png")
    plt.close()

if __name__ == '_main_':
    torch.multiprocessing.set_start_method("spawn")
    train()