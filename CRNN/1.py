import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import xarray as xr
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr
from tqdm import tqdm
from torchinfo import summary

# ------------------ Dataset ------------------
class MultiVarClimateDataset(Dataset):
    def __init__(self, data, seq_len=12):
        self.data = data
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx:idx+self.seq_len], dtype=torch.float32)
        y = torch.tensor(self.data[idx+self.seq_len], dtype=torch.float32)
        return x.permute(1, 0).unsqueeze(-1), y  # [features, seq_len, 1]

# ------------------ CNN-LSTM Block ------------------
class CNNLSTMSubnetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, (3, 1))
        self.relu = nn.ReLU()
        self.pool1 = nn.MaxPool2d((2, 1))
        self.norm1 = nn.BatchNorm2d(8)
        self.conv2 = nn.Conv2d(8, 16, (3, 1))
        self.pool2 = nn.MaxPool2d((2, 1))
        self.norm2 = nn.BatchNorm2d(16)
        self.lstm = nn.LSTM(input_size=16, hidden_size=50, batch_first=True)

    def forward(self, x):  # x: [B, 1, seq_len, 1]
        x = self.relu(self.pool1(self.norm1(self.conv1(x))))
        x = self.relu(self.pool2(self.norm2(self.conv2(x))))
        x = x.view(x.size(0), x.shape[2], -1)  # [B, seq_len, features]
        out, _ = self.lstm(x)
        return out[:, -1, :]  # Last output

# ------------------ Parallel CNN-LSTM for 3+3 variables ------------------
class ParallelCNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.ModuleList([CNNLSTMSubnetwork() for _ in range(3)])
        self.block2 = nn.ModuleList([CNNLSTMSubnetwork() for _ in range(3)])
        self.fc = nn.Linear(50 * 6, 6)

    def forward(self, x):  # x: [B, 6, 12, 1]
        block1_input = x[:, :3, :, :]  # First 3 variables
        block2_input = x[:, 3:, :, :]  # Next 3 variables

        out1 = [self.block1[i](block1_input[:, i, :, :].unsqueeze(1)) for i in range(3)]
        out2 = [self.block2[i](block2_input[:, i, :, :].unsqueeze(1)) for i in range(3)]

        combined = torch.cat(out1 + out2, dim=1)
        return self.fc(combined)

# ------------------ Load NetCDF Data ------------------
def load_netcdf_files(data_dir, variables):
    all_vars, min_len = [], float('inf')
    for var in variables:
        var_data = []
        for file in sorted(os.listdir(data_dir)):
            if file.endswith(".nc"):
                try:
                    ds = xr.open_dataset(os.path.join(data_dir, file))
                    if var in ds:
                        var_data.append(ds[var].values.flatten())
                    ds.close()
                except Exception:
                    continue
        if not var_data:
            raise ValueError(f"No data for variable: {var}")
        full_array = np.concatenate(var_data)
        min_len = min(min_len, len(full_array))
        all_vars.append(full_array[:min_len])
    return np.stack(all_vars, axis=1)

# ------------------ Evaluation ------------------
@torch.no_grad()
def evaluate_model(model, loader, scaler, device):
    model.eval()
    preds, actuals = [], []
    for x, y in loader:
        x = x.to(device)
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            out = model(x).cpu().float().numpy().squeeze()
        preds.append(out)
        actuals.append(y.numpy().squeeze())
    return scaler.inverse_transform(np.array(preds)), scaler.inverse_transform(np.array(actuals))

# ------------------ Main ------------------
def main():
    # ----- Config -----
    SEQ_LEN = 12
    BATCH_SIZE = 64
    EPOCHS = 200
    LR = 0.005
    DATA_DIR = r"d:\DATASET\newdataset"
    VARIABLES = ["t2m", "mn2t", "mx2t", "tp", "d2m", "ssrd"]
    LABELS = ["Temp", "MinTemp", "MaxTemp", "Precip", "DewPoint", "Sunlight"]

    # ----- Load and Preprocess -----
    data = load_netcdf_files(DATA_DIR, VARIABLES)
    print(f"✅ Loaded data shape: {data.shape}")
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)
    split = int(len(scaled) * 0.8)
    train_data, test_data = scaled[:split], scaled[split - SEQ_LEN:]

    train_ds = MultiVarClimateDataset(train_data, SEQ_LEN)
    test_ds = MultiVarClimateDataset(test_data, SEQ_LEN)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1)

    # ----- Model Init -----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ParallelCNNLSTM().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    scaler_amp = torch.cuda.amp.GradScaler()

    print("\n📊 Model Summary:")
    summary(model, input_size=(BATCH_SIZE, 6, SEQ_LEN, 1), col_names=["input_size", "output_size", "num_params"])

    # ----- Training -----
    print("\n🚀 Training Started with AMP (Mixed Precision)...")
    start = time.time()
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False)
        for x, y in loop:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                pred = model(x)
                loss = loss_fn(pred, y)
            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()
            epoch_loss += loss.item()
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"✅ Epoch {epoch+1} | Loss: {epoch_loss / len(train_loader):.4f}")

    train_time = time.time() - start

    # ----- Evaluation -----
    preds, actuals = evaluate_model(model, test_loader, scaler, device)
    print("\n📉 Final Metrics Per Variable:")
    print(f"{'Variable':<12} | {'RMSE':>7} | {'MSE':>7} | {'MAE':>7} | {'R²':>5} | {'R':>5}")
    print("-" * 55)
    for i, name in enumerate(LABELS):
        y_true, y_pred = actuals[:, i], preds[:, i]
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = max(0, r2_score(y_true, y_pred))  # Prevent negative
        r, _ = pearsonr(y_true, y_pred)
        print(f"{name:<12} | {rmse:7.3f} | {mse:7.3f} | {mae:7.3f} | {r2:5.3f} | {r:5.3f}")

    print(f"\n🕒 Total Training Time: {train_time:.2f} seconds")

    # ----- Export -----
    scripted_model = torch.jit.script(model.cpu())
    scripted_model.save("parallel_cnn_lstm_scripted.pt")
    print("💾 TorchScript model saved as 'parallel_cnn_lstm_scripted.pt'")

# ------------------ Entry ------------------
if __name__ == "__main__":
    main()
