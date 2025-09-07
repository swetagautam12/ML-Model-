import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import xarray as xr
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time
import os
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import matplotlib.patches as mpatches

# =============== Dataset Loader ================
class WeatherDataset(Dataset):
    def _init_(self, file_path, input_seq=5, output_seq=5):
        self.ds = xr.open_dataset(file_path)
        self.data = self.ds.to_array().squeeze().values  # shape: [T, H, W]
        self.data = np.nan_to_num(self.data, nan=0.0)
        self.input_seq = input_seq
        self.output_seq = output_seq

        self.samples = []
        for i in range(len(self.data) - input_seq - output_seq):
            X = self.data[i:i+input_seq]
            Y = self.data[i+input_seq:i+input_seq+output_seq]
            self.samples.append((X, Y))

    def _len_(self):
        return len(self.samples)

    def _getitem_(self, idx):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.float32).unsqueeze(1), torch.tensor(y, dtype=torch.float32).unsqueeze(1)

# =============== Parallel Architecture ================
class ParallelSTConvS2S(nn.Module):
    def _init_(self, in_channels=1, hidden_channels=32, kernel_size=3):
        super()._init_()
        padding = kernel_size // 2

        # Temporal path
        self.temporal_path = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, (3, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(hidden_channels),
            nn.LeakyReLU()
        )

        # Spatial path
        self.spatial_path = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, (1, kernel_size, kernel_size), padding=(0, padding, padding)),
            nn.BatchNorm3d(hidden_channels),
            nn.LeakyReLU()
        )

        # Decoder (merging both paths)
        self.decoder = nn.Sequential(
            nn.Conv3d(hidden_channels * 2, hidden_channels, kernel_size=1),
            nn.LeakyReLU(),
            nn.Conv3d(hidden_channels, 1, (1, kernel_size, kernel_size), padding=(0, padding, padding))
        )

    def forward(self, x):
        t_feat = self.temporal_path(x)
        s_feat = self.spatial_path(x)

        # Match sequence lengths (T dim) if they mismatch
        min_t = min(t_feat.shape[2], s_feat.shape[2])
        t_feat = t_feat[:, :, :min_t]
        s_feat = s_feat[:, :, :min_t]

        merged = torch.cat([t_feat, s_feat], dim=1)
        return self.decoder(merged)

# =============== Training Function ================
def train_model(dataset_path, input_seq=5, output_seq=5, epochs=10, batch_size=2, lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = WeatherDataset(dataset_path, input_seq, output_seq)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_set, test_set = torch.utils.data.random_split(dataset, [train_size, test_size])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1)

    model = ParallelSTConvS2S().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    rmse_list, mae_list, mse_list, r2_list = [], [], [], []
    start_time = time.time()

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            inputs = inputs.permute(0, 2, 1, 3, 4)
            targets = targets.permute(0, 2, 1, 3, 4)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

        # Evaluate on test set
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                inputs = inputs.permute(0, 2, 1, 3, 4)
                targets = targets.permute(0, 2, 1, 3, 4)
                outputs = model(inputs)
                y_true.append(targets.cpu().numpy())
                y_pred.append(outputs.cpu().numpy())
        model.train()

        y_true = np.concatenate(y_true, axis=0).flatten()
        y_pred = np.concatenate(y_pred, axis=0).flatten()
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        y_true_clean = y_true[mask]
        y_pred_clean = y_pred[mask]

        rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
        mae = mean_absolute_error(y_true_clean, y_pred_clean)
        mse = mean_squared_error(y_true_clean, y_pred_clean)
        r2 = r2_score(y_true_clean, y_pred_clean)

        rmse_list.append(rmse)
        mae_list.append(mae)
        mse_list.append(mse)
        r2_list.append(r2)

    train_time = time.time() - start_time
    print(f"\n--- Final Evaluation ---")
    print(f"RMSE: {rmse_list[-1]:.4f}, MAE: {mae_list[-1]:.4f}, MSE: {mse_list[-1]:.4f}, R²: {r2_list[-1]:.4f}")
    print(f"Training Time: {train_time:.2f} seconds")

    # =============== Plotting ================
    plt.figure(figsize=(15, 8))
    plt.subplot(2, 3, 1); plt.plot(train_losses); plt.title("Loss")
    plt.subplot(2, 3, 2); plt.plot(rmse_list); plt.title("RMSE")
    plt.subplot(2, 3, 3); plt.plot(mae_list); plt.title("MAE")
    plt.subplot(2, 3, 4); plt.plot(mse_list); plt.title("MSE")
    plt.subplot(2, 3, 5); plt.plot(r2_list); plt.title("R²")
    plt.tight_layout(); plt.show()

    # =============== Visualization ================
    try:
        y_true_map = np.mean(np.concatenate(y_true).reshape(-1, output_seq, 1, dataset.data.shape[1], dataset.data.shape[2]), axis=(0, 1))
        y_pred_map = np.mean(np.concatenate(y_pred).reshape(-1, output_seq, 1, dataset.data.shape[1], dataset.data.shape[2]), axis=(0, 1))

        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        im1 = axs[0].imshow(y_true_map, cmap='Blues'); axs[0].set_title("True Mean")
        plt.colorbar(im1, ax=axs[0])
        im2 = axs[1].imshow(y_pred_map, cmap='Oranges'); axs[1].set_title("Pred Mean")
        plt.colorbar(im2, ax=axs[1])
        plt.suptitle("True vs Predicted Precipitation (Mean Map)")
        plt.tight_layout(); plt.show()
    except Exception as e:
        print(f"Visualization error: {e}")

# =============== Entry ================
if __name__ == "_main_":
    dataset_path = "/home/hemant/Desktop/DATASET/temperature_1/p1_Tmax_Summer_rcp45_mean_v1.0.nc"
    train_model(dataset_path, epochs=10, batch_size=2)