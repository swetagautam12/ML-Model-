import xarray as xr
import pandas as pd
import glob
import os

# --------- CONFIG ---------
data_path = r'd:\DATASET\cfsr'
var_name = 'x'  # 'x' = input, 'y' = target
samples_to_load = 5
time_steps = 5
target_rows = 10  # Final number of rows to print

# --------- Load Files ---------
file_list = sorted(glob.glob(os.path.join(data_path, "dataset-ucar-*.nc")))
if not file_list:
    print("❌ No files found.")
    exit()

print(f"✅ Found {len(file_list)} files. Loading...")

rows = []

for file in file_list:
    ds = xr.open_dataset(file)
    if var_name not in ds:
        print(f"⚠️ Skipping {file} (no variable '{var_name}')")
        continue

    # Truncate to a few samples and time steps
    data = ds[var_name].isel(sample=slice(0, samples_to_load), time=slice(0, time_steps))

    # Average over lat/lon to get 1 value per sample-time
    averaged = data.mean(dim=['lat', 'lon'])

    # Convert to DataFrame
    df = averaged.to_dataframe().reset_index().dropna()

    rows.append(df)
    if sum(len(x) for x in rows) >= target_rows:
        break

# --------- Combine and Show ---------
if not rows:
    print("❌ No data loaded.")
else:
    final_df = pd.concat(rows, ignore_index=True)
    print("\n✅ First 10 (sample, time) entries (averaged over lat/lon):\n")
    print(final_df.head(10).to_string(index=False))
