import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import matplotlib.patches as mpatches
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torch.cuda.amp import autocast, GradScaler
from torchinfo import summary
import os, time, gc

# ================= Dataset =================
class WeatherDataset(Dataset):
    def _init_(self, file_path, input_seq=5, output_seq=5):
        self.ds = xr.open_dataset(file_path)
        self.data = self.ds.to_array().squeeze().values  # [T, H, W]
        self.data = np.nan_to_num(self.data, nan=0.0)
        self.input_seq = input_seq
        self.output_seq = output_seq
        self.samples = [
            (self.data[i:i+input_seq], self.data[i+input_seq:i+input_seq+output_seq])
            for i in range(len(self.data) - input_seq - output_seq)
        ]

    def _len_(self):
        return len(self.samples)

    def _getitem_(self, idx):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.float32).unsqueeze(1), torch.tensor(y, dtype=torch.float32).unsqueeze(1)

# ================= Model =================
class STConvS2S(nn.Module):
    def _init_(self, in_channels=1, hidden_channels=16, kernel_size=3):
        super(STConvS2S, self)._init_()
        padding = kernel_size // 2
        self.temporal = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, (3, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(hidden_channels),
            nn.LeakyReLU()
        )
        self.spatial = nn.Sequential(
            nn.Conv3d(hidden_channels, hidden_channels, (1, kernel_size, kernel_size), padding=(0, padding, padding)),
            nn.BatchNorm3d(hidden_channels),
            nn.LeakyReLU(),
            nn.Conv3d(hidden_channels, 1, (1, kernel_size, kernel_size), padding=(0, padding, padding))
        )

    def forward(self, x):
        x = self.temporal(x)
        return self.spatial(x)

# ================= Training Function =================
def train_model(dataset_path, input_seq=5, output_seq=5, epochs=20, batch_size=1, lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gc.collect(); torch.cuda.empty_cache()

    dataset = WeatherDataset(dataset_path, input_seq, output_seq)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_set, test_set = torch.utils.data.random_split(dataset, [train_size, test_size])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1)

    base_model = STConvS2S().to(device)

    # ✅ Correct Model Summary Shape: [B, C, T, H, W]
    print("\n[Model Summary]")
    summary(base_model, input_size=(1, 1, input_seq, 180, 360))  # Adjust H and W if needed

    model = nn.DataParallel(base_model)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scaler = GradScaler()

    train_losses, rmse_list, mae_list, mse_list, r2_list = [], [], [], [], []
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            inputs = inputs.permute(0, 2, 1, 3, 4)  # [B, T, C, H, W] → [B, C, T, H, W]
            targets = targets.permute(0, 2, 1, 3, 4)

            optimizer.zero_grad()
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")
        torch.cuda.empty_cache()

        # ========== Evaluation ==========
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                inputs = inputs.permute(0, 2, 1, 3, 4)
                targets = targets.permute(0, 2, 1, 3, 4)
                with autocast():
                    outputs = model(inputs)
                y_true.append(targets.cpu().numpy())
                y_pred.append(outputs.cpu().numpy())

        y_true_np = np.concatenate(y_true, axis=0).flatten()
        y_pred_np = np.concatenate(y_pred, axis=0).flatten()
        mask = ~np.isnan(y_true_np) & ~np.isnan(y_pred_np)

        rmse = np.sqrt(mean_squared_error(y_true_np[mask], y_pred_np[mask]))
        mae = mean_absolute_error(y_true_np[mask], y_pred_np[mask])
        mse = mean_squared_error(y_true_np[mask], y_pred_np[mask])
        r2 = r2_score(y_true_np[mask], y_pred_np[mask])

        rmse_list.append(rmse)
        mae_list.append(mae)
        mse_list.append(mse)
        r2_list.append(r2)

    train_time = time.time() - start_time
    print(f"\n--- Final Evaluation ---")
    print(f"RMSE: {rmse:.4f}, MAE: {mae:.4f}, MSE: {mse:.4f}, R²: {r2:.4f}")
    print(f"Training Time: {train_time:.2f} seconds")

    # ========== Plot Loss & Metrics ==========
    epochs_range = range(1, epochs + 1)
    plt.figure(figsize=(15, 8))
    plt.subplot(2, 3, 1); plt.plot(epochs_range, train_losses, 'b-o'); plt.title("Training Loss")
    plt.subplot(2, 3, 2); plt.plot(epochs_range, rmse_list, 'g-o'); plt.title("RMSE")
    plt.subplot(2, 3, 3); plt.plot(epochs_range, mae_list, 'orange'); plt.title("MAE")
    plt.subplot(2, 3, 4); plt.plot(epochs_range, mse_list, 'purple'); plt.title("MSE")
    plt.subplot(2, 3, 5); plt.plot(epochs_range, r2_list, 'red'); plt.title("R² Score")
    plt.tight_layout(); plt.show()

    # ========== Map Plot ==========
    try:
        mean_true = np.mean(np.concatenate(y_true, axis=0), axis=0).squeeze()
        mean_pred = np.mean(np.concatenate(y_pred, axis=0), axis=0).squeeze()

        if mean_true.ndim == 3:
            mean_true = mean_true[0]
            mean_pred = mean_pred[0]

        levels = [20, 25, 30, 35, 40, 45, 50]
        weather_labels = ['Cool', 'Mild', 'Warm', 'Hot', 'Very Hot', 'Extreme']
        cmap = plt.get_cmap('coolwarm')
        norm = BoundaryNorm(levels, ncolors=cmap.N, clip=True)

        fig, axs = plt.subplots(1, 2, figsize=(15, 6))
        im1 = axs[0].imshow(mean_true, cmap=cmap, norm=norm); axs[0].set_title('Mean Ground Truth')
        cbar1 = plt.colorbar(im1, ax=axs[0], orientation='vertical', ticks=levels)
        cbar1.set_label('Temperature (°C)')
        im2 = axs[1].imshow(mean_pred, cmap=cmap, norm=norm); axs[1].set_title('Mean Prediction')
        cbar2 = plt.colorbar(im2, ax=axs[1], orientation='vertical', ticks=levels)
        cbar2.set_label('Temperature (°C)')

        legend_patches = []
        for i in range(len(weather_labels)):
            color = cmap(norm((levels[i] + levels[i + 1]) / 2))
            patch = mpatches.Patch(color=color, label=f"{levels[i]}–{levels[i+1]}°C: {weather_labels[i]}")
            legend_patches.append(patch)

        plt.figlegend(handles=legend_patches, loc='lower center', ncol=len(weather_labels), fontsize=9, frameon=True)
        plt.suptitle("Spatiotemporal Forecast Visualization with Weather Labels", fontsize=14)
        plt.tight_layout(rect=[0, 0.1, 1, 0.95])
        plt.show()

    except Exception as e:
        print(f"Visualization error: {e}")

# ========== Run ==========
if __name__ == "_main_":
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    dataset_path = "/home/hemant/Desktop/DATASET/temperature_1/p1_Tmax_Summer_rcp45_mean_v1.0.nc"
    train_model(dataset_path, epochs=20, batch_size=1)