import os, glob, time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------- Configuration ----------------
SEQ_IN = 3
SEQ_OUT = 2
BATCH_SIZE = 4
EPOCHS = 20
LR = 1e-3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_FOLDER = "/home/hemant/Desktop/DATASET/rainfall_30"
VARIABLE = 'precipitation'

# ---------------- Dataset Loader ----------------
class WeatherDataset(Dataset):
    def _init_(self, data):
        self.data = data
        self.samples = self.create_sequences()

    def create_sequences(self):
        samples = []
        total = self.data.shape[0]
        for i in range(total - (SEQ_IN + SEQ_OUT)):
            x = self.data[i:i+SEQ_IN]
            y = self.data[i+SEQ_IN:i+SEQ_IN+SEQ_OUT]
            samples.append((x, y))
        return samples

    def _len_(self):
        return len(self.samples)

    def _getitem_(self, idx):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

# ---------------- Parallel Architecture ----------------
class ParallelSTConvS2S(nn.Module):
    def _init_(self, in_channels=1, hidden_channels=16, out_channels=1, kernel_size=3):
        super()._init_()

        self.temporal_path = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, kernel_size=(kernel_size, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(hidden_channels),
            nn.LeakyReLU(0.01)
        )

        self.spatial_path = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, kernel_size=(kernel_size, kernel_size, kernel_size), padding=(1, 1, 1)),
            nn.BatchNorm3d(hidden_channels),
            nn.LeakyReLU(0.01)
        )

        self.decoder = nn.Sequential(
            nn.Conv3d(hidden_channels * 2, hidden_channels, kernel_size=1),
            nn.BatchNorm3d(hidden_channels),
            nn.LeakyReLU(0.01),
            nn.Conv3d(hidden_channels, out_channels, kernel_size=1)
        )

    def forward(self, x):
        t_feat = self.temporal_path(x)
        s_feat = self.spatial_path(x)
        assert t_feat.shape == s_feat.shape, f"Shape mismatch: {t_feat.shape} vs {s_feat.shape}"
        merged = torch.cat([t_feat, s_feat], dim=1)
        return self.decoder(merged)

# ---------------- Training Script ----------------
def main():
    print("📂 Loading NetCDF files...")
    files = sorted(glob.glob(os.path.join(DATA_FOLDER, '*.nc')))
    if len(files) == 0:
        raise FileNotFoundError("❌ No .nc files found.")

    ds = xr.open_mfdataset(files, combine='by_coords')
    if VARIABLE not in ds:
        raise KeyError(f"❌ Variable '{VARIABLE}' not found in dataset.")

    data = ds[VARIABLE].values
    print(f"✅ Loaded {VARIABLE} with shape {data.shape}")

    data = np.nan_to_num(data)
    data = (data - np.mean(data)) / np.std(data)

    data = data[..., np.newaxis].transpose(0, 3, 1, 2)  # (T, C, H, W)

    dataset = WeatherDataset(data)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = ParallelSTConvS2S().to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print("🚀 Training started...")
    start = time.time()
    loss_per_epoch = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            x = x.to(DEVICE).permute(0, 2, 1, 3, 4)
            y = y.to(DEVICE).permute(0, 2, 1, 3, 4)

            optimizer.zero_grad()
            out = model(x)

            if out.shape[2] > y.shape[2]:
                out = out[:, :, :y.shape[2], :, :]
            elif out.shape[2] < y.shape[2]:
                y = y[:, :, :out.shape[2], :, :]

            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        loss_per_epoch.append(avg_loss)
        print(f"📉 Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f}")

    end = time.time()

    # --------------- Evaluation ----------------
    print("🧪 Evaluating model...")
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(DEVICE).permute(0, 2, 1, 3, 4)
            y = y.to(DEVICE).permute(0, 2, 1, 3, 4)

            output = model(x)

            if output.shape[2] > y.shape[2]:
                output = output[:, :, :y.shape[2], :, :]
            elif output.shape[2] < y.shape[2]:
                y = y[:, :, :output.shape[2], :, :]

            y_true.append(y.cpu().numpy())
            y_pred.append(output.cpu().numpy())

    y_true_np = np.concatenate(y_true).flatten()
    y_pred_np = np.concatenate(y_pred).flatten()

    rmse = np.sqrt(mean_squared_error(y_true_np, y_pred_np))
    mse = mean_squared_error(y_true_np, y_pred_np)
    mae = mean_absolute_error(y_true_np, y_pred_np)
    r2 = r2_score(y_true_np, y_pred_np)

    print(f"\n📊 Final Evaluation Metrics:")
    print(f"✅ RMSE: {rmse:.4f}")
    print(f"✅ MSE : {mse:.4f}")
    print(f"✅ MAE : {mae:.4f}")
    print(f"✅ R²  : {r2:.4f}")
    print(f"⏱  Training Time: {(end - start):.2f} seconds")

    # ------------------- Plots -------------------
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, EPOCHS + 1), loss_per_epoch, marker='o')
    plt.title("Training Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("training_loss.png")
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.bar(['RMSE', 'MSE', 'MAE', 'R²'], [rmse, mse, mae, r2], color='skyblue')
    plt.title("Evaluation Metrics")
    plt.ylabel("Score")
    plt.tight_layout()
    plt.savefig("evaluation_metrics.png")
    plt.show()

    print("🗺 Plotting mean prediction vs actual map...")
    y_true_map = np.concatenate(y_true).reshape(-1, SEQ_OUT, 1, data.shape[2], data.shape[3])
    y_pred_map = np.concatenate(y_pred).reshape(-1, SEQ_OUT, 1, data.shape[2], data.shape[3])

    mean_true = y_true_map.mean(axis=(0, 1)).squeeze()
    mean_pred = y_pred_map.mean(axis=(0, 1)).squeeze()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im1 = axes[0].imshow(mean_true, cmap='Blues')
    axes[0].set_title('Mean True Precipitation')
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    im2 = axes[1].imshow(mean_pred, cmap='Oranges')
    axes[1].set_title('Mean Predicted Precipitation')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig("mean_prediction_vs_true.png")
    plt.show()

if __name__ == "_main_":
    main()