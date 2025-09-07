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
from fairscale.nn.pipe import Pipe
from torchinfo import summary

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

# ----------------- STConvS2S Layers -----------------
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

class FinalConv(nn.Module):
    def _init_(self, in_ch):
        super()._init_()
        self.conv = nn.Conv3d(in_ch, 1, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

# ----------------- Pipeline Model Builder -----------------
def build_stconvs2s_pipeline(in_len, out_len, print_summary=True):
    layers = [
        TemporalBlock(1, 32, 3),
        SpatialBlock(32, 3),
        TemporalGenBlock(32, in_len, out_len),
        FinalConv(32)
    ]
    if print_summary:
        model_seq = nn.Sequential(*layers)
        dummy_input = torch.randn(1, 1, in_len, 64, 64)
        print("\n[Model Summary]")
        summary(model_seq, input_data=dummy_input, col_names=["input_size", "output_size", "num_params"])
    balance = [4]  # all layers on one GPU
    devices = ['cuda']
    return Pipe(nn.Sequential(*layers), balance=balance, devices=devices)

# ----------------- Evaluation -----------------
def evaluate(y_true, y_pred):
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    if np.all(y_true == y_true[0]):  # Avoid division by zero in R^2
        r2 = 0.0
    else:
        r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    return mse, rmse, mae, r2

# ----------------- Training -----------------
def train():
    print("[INFO] Starting training...")
    path = "/home/hemant/Desktop/DATASET/chirps"
    input_len = 5
    output_len = 5
    batch_size = 8
    epochs = 20
    lr = 1e-3

    dataset = RainfallDataset(path, input_len, output_len)
    if len(dataset) == 0:
        print("[ERROR] No samples found.")
        return

    train_len = int(0.6 * len(dataset))
    val_len = int(0.2 * len(dataset))
    test_len = len(dataset) - train_len - val_len
    train_ds, val_ds, test_ds = random_split(dataset, [train_len, val_len, test_len])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1)

    model = build_stconvs2s_pipeline(input_len, output_len, print_summary=True)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_losses = []
    start = time.time()
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.cuda(), y.cuda()
            pred = model(x)
            loss = loss_fn(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")
    end = time.time()
    print(f"Training Time: {end - start:.2f} seconds")

    # Evaluation
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.cuda(), y.cuda()
            pred = model(x)
            y_true.append(y.cpu().numpy())
            y_pred.append(pred.cpu().numpy())

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    mse, rmse, mae, r2 = evaluate(y_true, y_pred)
    print(f"\nTest Metrics:\nMSE: {mse:.4f}\nRMSE: {rmse:.4f}\nMAE: {mae:.4f}\nR²: {r2:.4f}")

    # Plot loss
    plt.plot(train_losses, label='Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Loss Curve')
    plt.grid()
    plt.legend()
    plt.show()

    # Plot predicted vs actual
    pred_map = np.squeeze(y_pred[0][0])
    true_map = np.squeeze(y_true[0][0])
    for t in range(pred_map.shape[0]):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        axs[0].imshow(true_map[t], cmap='Blues')
        axs[0].set_title(f"True t+{t+1}")
        axs[1].imshow(pred_map[t], cmap='Oranges')
        axs[1].set_title(f"Predicted t+{t+1}")
        plt.suptitle(f"Time Step t+{t+1}")
        plt.tight_layout()
        plt.show()

if __name__ == "_main_":
    train()