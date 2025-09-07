import torch
import torch.nn as nn
import xarray as xr
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time
from torch.utils.data import Dataset, DataLoader
import os
import glob
import matplotlib.pyplot as plt

# ---------------------------
# CONFIGURATION
# ---------------------------
SEQ_IN = 3
SEQ_OUT = 2
BATCH_SIZE = 2  # Reduced to save memory
EPOCHS = 30
LEARNING_RATE = 1e-3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DATA_FOLDER = "/media/hemant/HEMANT/DATASET/rainfall_30"
SELECTED_VAR = 'precipitation'

# ---------------------------
# Dataset Loader
# ---------------------------
class WeatherDataset(Dataset):
    def _init_(self, data):
        self.data = data
        self.samples = self.create_sequences()

    def create_sequences(self):
        samples = []
        total_steps = self.data.shape[0]
        for i in range(total_steps - (SEQ_IN + SEQ_OUT)):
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
# STConvS2S Model Blocks
# ---------------------------
class TemporalBlock(nn.Module):
    def _init_(self, in_channels, out_channels, kernel_size):
        super()._init_()
        self.conv = nn.Conv3d(in_channels, out_channels, (kernel_size, 1, 1), padding=(kernel_size - 1, 0, 0))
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
    def _init_(self, in_channels=1, hidden_channels=8, kernel_size=3):  # Reduced hidden channels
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
# Training Function
# ---------------------------
def main():
    print("📂 Reading multiple NetCDF files from folder...")
    file_pattern = os.path.join(DATA_FOLDER, '*.nc')
    file_list = sorted(glob.glob(file_pattern))

    if len(file_list) == 0:
        raise FileNotFoundError(f"❌ No .nc files found in {DATA_FOLDER}")

    print(f"📦 Found {len(file_list)} NetCDF files. Merging...")
    ds = xr.open_mfdataset(file_list, combine='by_coords')

    if SELECTED_VAR not in ds.data_vars:
        raise ValueError(f"❌ Variable '{SELECTED_VAR}' not found in dataset. Available: {list(ds.data_vars)}")

    data = ds[SELECTED_VAR].values
    print(f"✅ Loaded variable '{SELECTED_VAR}' with shape: {data.shape}")

    data = np.nan_to_num(data)
    data = (data - data.mean()) / data.std()

    if data.shape[0] < SEQ_IN + SEQ_OUT:
        raise ValueError(f"❌ Not enough time steps: need ≥ {SEQ_IN + SEQ_OUT}, found {data.shape[0]}")

    data = data[..., np.newaxis]  # (T, H, W, 1)
    data = data.transpose(0, 3, 1, 2)  # (T, C, H, W)

    dataset = WeatherDataset(data)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = STConvS2S().to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("🚀 Training model...")
    start_time = time.time()
    loss_per_epoch = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for X, Y in train_loader:
            X = X.to(DEVICE).permute(0, 2, 1, 3, 4)
            Y = Y.to(DEVICE).permute(0, 2, 1, 3, 4)

            optimizer.zero_grad()
            out = model(X)

            if out.shape[2] > Y.shape[2]:
                out = out[:, :, :Y.shape[2], :, :]
            elif out.shape[2] < Y.shape[2]:
                Y = Y[:, :, :out.shape[2], :, :]

            loss = criterion(out, Y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            torch.cuda.empty_cache()  # free up memory

        avg_loss = total_loss / len(train_loader)
        loss_per_epoch.append(avg_loss)
        print(f"📉 Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f}")

    end_time = time.time()

    print("🧪 Evaluating model...")
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for X, Y in val_loader:
            X = X.to(DEVICE).permute(0, 2, 1, 3, 4)
            Y = Y.to(DEVICE).permute(0, 2, 1, 3, 4)

            output = model(X)

            if output.shape[2] > Y.shape[2]:
                output = output[:, :, :Y.shape[2], :, :]
            elif output.shape[2] < Y.shape[2]:
                Y = Y[:, :, :output.shape[2], :, :]

            y_true.append(Y.cpu().numpy())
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
    print(f"⏱  Training Time: {(end_time - start_time):.2f} seconds")

    # ---------------------------
    # 📈 Plot Training Loss Curve
    # ---------------------------
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, EPOCHS + 1), loss_per_epoch, marker='o')
    plt.title('Training Loss per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("training_loss.png")
    plt.show()

    # ---------------------------
    # 📊 Plot Evaluation Metrics
    # ---------------------------
    plt.figure(figsize=(8, 5))
    metrics = ['RMSE', 'MSE', 'MAE', 'R²']
    scores = [rmse, mse, mae, r2]
    plt.bar(metrics, scores, color='skyblue')
    plt.title('Evaluation Metrics')
    plt.ylabel('Score')
    plt.tight_layout()
    plt.savefig("evaluation_metrics.png")
    plt.show()

    # ---------------------------
    # 🗺 Map Plot: Mean Prediction vs Actual
    # ---------------------------
    print("🗺 Plotting prediction vs actual map (mean)...")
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

if __name__ == '_main_':
    main()