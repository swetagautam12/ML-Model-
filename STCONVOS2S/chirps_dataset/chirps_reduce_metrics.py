import os
import glob
import time
import torch
import torch.nn as nn
import torch.optim as optim
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm

# Dataset Inspection
print("\n[INSPECTION] Inspecting first .nc file in data/chirps/")
path = "/media/hemant/HEMANT/DATASET/chirps"
files = sorted(glob.glob(os.path.join(path, "*.nc")))
if not files:
    print("[ERROR] No .nc files found in:", path)
    exit()
ds = xr.open_dataset(files[0])
print(f"\n📄 File: {os.path.basename(files[0])}")
print("Variables:")
for var in ds.variables:
    print(f" - {var}: shape={ds[var].shape}, dims={ds[var].dims}")
print()

# Dataset
class RainfallDataset(Dataset):
    def _init_(self, path, input_len=5, output_len=5):
        self.samples = []
        self.input_len = input_len
        self.output_len = output_len
        self.var_name = "precip"
        print(f"[DEBUG] Required minimum timesteps: {input_len + output_len}")
        for file in sorted(glob.glob(os.path.join(path, "*.nc"))):
            ds = xr.open_dataset(file)
            if self.var_name not in ds:
                print(f"[WARNING] '{self.var_name}' not in {file}. Skipping.")
                continue
            data = np.nan_to_num(ds[self.var_name].values)
            print(f"[DEBUG] {file} - shape: {data.shape}")
            if data.ndim != 3:
                print(f"[WARNING] {file} is not 3D. Skipping.")
                continue
            for i in range(data.shape[0] - input_len - output_len):
                x = data[i:i + input_len]
                y = data[i + input_len:i + input_len + output_len]
                self.samples.append((x, y))
        print(f"[INFO] Total samples collected: {len(self.samples)}")

    def _len_(self):
        return len(self.samples)

    def _getitem_(self, idx):
        x, y = self.samples[idx]
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(1).permute(1, 0, 2, 3)
        y = torch.tensor(y, dtype=torch.float32).unsqueeze(1).permute(1, 0, 2, 3)
        return x, y

# STConvS2S Model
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
    def _init_(self, in_ch=1, ch=16, k=3, in_len=5, out_len=5):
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

# Metrics
def evaluate(y_true, y_pred):
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mse, rmse, mae, r2

# Training
def main():
    data_path = "/media/hemant/HEMANT/DATASET/chirps"
    input_len = 5
    output_len = 5
    batch_size = 16
    epochs = 10
    lr = 1e-3

    dataset = RainfallDataset(data_path, input_len, output_len)
    if len(dataset) == 0:
        print("[ERROR] Dataset has 0 samples.")
        return

    train_len = int(0.6 * len(dataset))
    val_len = int(0.2 * len(dataset))
    test_len = len(dataset) - train_len - val_len
    train_ds, val_ds, test_ds = random_split(dataset, [train_len, val_len, test_len])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = STConvS2S(in_len=input_len, out_len=output_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_losses = []
    print("Training started...")
    start = time.time()
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = loss_fn(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        train_losses.append(epoch_loss / len(train_loader))
        print(f"Epoch {epoch+1}: Loss = {train_losses[-1]:.4f}")
    end = time.time()
    print(f"Training Time: {end - start:.2f} sec")

    # Evaluation
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            y_true.append(y.cpu().numpy())
            y_pred.append(pred.cpu().numpy())

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    mse, rmse, mae, r2 = evaluate(y_true, y_pred)
    print(f"\nTest Metrics:\nMSE: {mse:.4f}\nRMSE: {rmse:.4f}\nMAE: {mae:.4f}\nR²: {r2:.4f}")

    # Plot: Training loss
    plt.figure()
    plt.plot(train_losses, label='Training Loss')
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title("Training Loss Curve")
    plt.grid()
    plt.legend()
    plt.show()

    # Plot: Predictions vs Ground Truth
    example_idx = 0
    pred_map = np.squeeze(y_pred[example_idx][0])  # (T, H, W)
    true_map = np.squeeze(y_true[example_idx][0])  # (T, H, W)

    for t in range(pred_map.shape[0]):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        axs[0].imshow(true_map[t], cmap='Blues')
        axs[0].set_title(f"True - t+{t+1}")
        axs[1].imshow(pred_map[t], cmap='Oranges')
        axs[1].set_title(f"Predicted - t+{t+1}")
        plt.suptitle(f"Time Step t+{t+1}")
        plt.tight_layout()
        plt.show()

    # Plot: Final metric bar chart
    plt.figure(figsize=(6, 4))
    metrics = ['MSE', 'RMSE', 'MAE', 'R²']
    values = [mse, rmse, mae, r2]
    bars = plt.bar(metrics, values, color=['blue', 'green', 'orange', 'red'])
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + 0.1, yval + 0.01, f'{yval:.2f}', fontsize=10)
    plt.title("Evaluation Metrics")
    plt.ylabel("Score")
    plt.tight_layout()
    plt.show()

if __name__ == "_main_":
    main()