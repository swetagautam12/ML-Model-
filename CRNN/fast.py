import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr
import xarray as xr
import time
from tqdm import tqdm
from torchinfo import summary

# ------------------ Dataset & Model Classes ------------------
class MultiVarClimateDataset(Dataset):
    def __init__(self, data, seq_len=12):
        self.data = data
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = self.data[idx:idx+self.seq_len]
        y = self.data[idx+self.seq_len]
        x = torch.FloatTensor(x).permute(1, 0).unsqueeze(-1)  # [features, time, 1]
        return x, torch.FloatTensor(y)

class CNNLSTMSubnetwork(nn.Module):
    def __init__(self):
        super(CNNLSTMSubnetwork, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, (3, 1))
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d((2, 1))
        self.norm = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, (3, 1))
        self.pool2 = nn.MaxPool2d((2, 1))
        self.norm2 = nn.BatchNorm2d(32)
        self.lstm = nn.LSTM(input_size=32, hidden_size=100, batch_first=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(self.pool(self.norm(x)))
        x = self.conv2(x)
        x = self.relu(self.pool2(self.norm2(x)))
        x = x.view(x.size(0), x.shape[2], -1)
        out, _ = self.lstm(x)
        return out[:, -1, :]

class ParallelCNNLSTM(nn.Module):
    def __init__(self, num_streams=6):
        super(ParallelCNNLSTM, self).__init__()
        self.subnets = nn.ModuleList([CNNLSTMSubnetwork() for _ in range(num_streams)])
        self.fc = nn.Linear(100 * num_streams, num_streams)

    def forward(self, x):  # x: [B, 6, 12, 1]
        outputs = [self.subnets[i](x[:, i, :, :].unsqueeze(1)) for i in range(x.size(1))]
        out = torch.cat(outputs, dim=1)
        return self.fc(out)

# ------------------ Utility ------------------
def load_netcdf_files(data_dir, variables):
    all_vars = []
    min_len = float('inf')
    loaded_data = {}
    for var in variables:
        var_data = []
        print(f"\n🔍 Searching for variable: {var}")
        for file in sorted(os.listdir(data_dir)):
            if file.endswith(".nc"):
                path = os.path.join(data_dir, file)
                try:
                    ds = xr.open_dataset(path)
                    if var in ds:
                        array = ds[var].values.flatten()
                        var_data.append(array)
                        print(f"✅ Found '{var}' in {file}, shape: {array.shape}")
                    else:
                        print(f"❌ '{var}' not found in {file}")
                    ds.close()
                except Exception as e:
                    print(f"⚠️ Error reading {file}: {e}")
        if not var_data:
            raise ValueError(f"🚨 No data found for variable '{var}' in any .nc file!")
        full_var_array = np.concatenate(var_data)
        loaded_data[var] = full_var_array
        min_len = min(min_len, len(full_var_array))
    print(f"\n📏 Shortest variable length (aligned to): {min_len}")
    for var in variables:
        trimmed = loaded_data[var][:min_len]
        all_vars.append(trimmed)
    data = np.stack(all_vars, axis=1)
    return data

# ------------------ Main ------------------
def main():
    # ----------- Config -----------
    SEQ_LEN = 12
    BATCH_SIZE = 20
    EPOCHS = 5
    LR = 0.005
    DATA_DIR = r"d:\DATASET\temperature_1\newdataset"
    VARIABLES = ["t2m", "mn2t", "mx2t", "tp", "d2m", "ssrd"]
    VARIABLE_LABELS = ["Temp", "MinTemp", "MaxTemp", "Precip", "DewPoint", "Sunlight"]

    # ----------- Load & Preprocess Data -----------
    data = load_netcdf_files(DATA_DIR, VARIABLES)
    print(f"\n📦 Final aligned dataset shape: {data.shape}")
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)
    train_size = int(len(scaled_data) * 0.8)
    train_data = scaled_data[:train_size]
    test_data = scaled_data[train_size - SEQ_LEN:]

    train_dataset = MultiVarClimateDataset(train_data, SEQ_LEN)
    test_dataset = MultiVarClimateDataset(test_data, SEQ_LEN)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ParallelCNNLSTM(num_streams=6).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print("\n📊 Model Architecture Summary:")
    summary(model, input_size=(BATCH_SIZE, 6, SEQ_LEN, 1), col_names=["input_size", "output_size", "num_params"])

    # ----------- Training -----------
    print("\n🚀 Starting Training...")
    start_time = time.time()
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False)
        for x_batch, y_batch in loop:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            output = model(x_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Per-epoch validation
        model.eval()
        preds_epoch, actuals_epoch = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device)
                out = model(x)
                preds_epoch.append(out.cpu().numpy().squeeze())
                actuals_epoch.append(y.numpy().squeeze())

        preds_epoch = np.array(preds_epoch)
        actuals_epoch = np.array(actuals_epoch)
        preds_epoch_inv = scaler.inverse_transform(preds_epoch)
        actuals_epoch_inv = scaler.inverse_transform(actuals_epoch)

        print(f"\n📈 Epoch {epoch+1} Variable Metrics:")
        for i, name in enumerate(VARIABLE_LABELS):
            y_true = actuals_epoch_inv[:, i]
            y_pred = preds_epoch_inv[:, i]
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)
            r, _ = pearsonr(y_true, y_pred)
            print(f"  {name:<10} ➤ RMSE: {rmse:.4f}, R²: {r2:.4f}, R: {r:.4f}")

        print(f"✅ Epoch {epoch+1} | Avg Loss: {total_loss / len(train_loader):.4f}")

    train_time = time.time() - start_time

    # ----------- Final Evaluation -----------
    model.eval()
    preds, actuals = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            out = model(x)
            preds.append(out.cpu().numpy().squeeze())
            actuals.append(y.numpy().squeeze())

    preds = np.array(preds)
    actuals = np.array(actuals)
    preds_inv = scaler.inverse_transform(preds)
    actuals_inv = scaler.inverse_transform(actuals)

    print("\n📉 Final Metrics Per Variable:")
    print(f"{'Variable':<12} | {'RMSE':>8} | {'MSE':>8} | {'MAE':>8} | {'R²':>6} | {'R':>6}")
    print("-" * 60)
    for i, name in enumerate(VARIABLE_LABELS):
        y_true = actuals_inv[:, i]
        y_pred = preds_inv[:, i]
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        r, _ = pearsonr(y_true, y_pred)
        print(f"{name:<12} | {rmse:8.4f} | {mse:8.4f} | {mae:8.4f} | {r2:6.4f} | {r:6.4f}")
        if rmse > 0.9:
            plt.figure(figsize=(10, 4))
            plt.plot(y_true, label='Actual')
            plt.plot(y_pred, label='Predicted')
            plt.title(f"{name} Prediction (RMSE > 0.9)")
            plt.xlabel("Time Step")
            plt.ylabel(name)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.show()

    print(f"\n🕒 Total Training Time: {train_time:.2f} seconds")

# ------------------ Run Safely ------------------
if __name__ == "__main__":
    main()
