#to convert landsat and modis to .npy
import os
import numpy as np
from tqdm import tqdm

CIA_DIR  = '/Users/sharo2/Downloads/cia/data/CIA'
OUT_DIR  = '/Users/sharo2/Downloads/cia/CIA_npy'
os.makedirs(f'{OUT_DIR}/Landsat', exist_ok=True)
os.makedirs(f'{OUT_DIR}/MODIS',   exist_ok=True)

# From CIA_readme.txt
COLS  = 1720
ROWS  = 2040
BANDS = 6

def convert_landsat(in_path, out_path):
    # BIL: data arranged as row1-band1, row1-band2...row1-band6, row2-band1...
    raw = np.fromfile(in_path, dtype=np.int16)
    arr = raw.reshape(ROWS, BANDS, COLS)      # BIL shape
    arr = arr.transpose(1, 0, 2)              # → (bands, rows, cols)
    arr = arr.astype(np.float32) / 10000.0
    arr = np.clip(arr, 0, 1)
    np.save(out_path, arr)

def convert_modis(in_path, out_path):
    # BSQ: data arranged as all-band1, all-band2... all-band6
    raw = np.fromfile(in_path, dtype=np.int16)
    arr = raw.reshape(BANDS, ROWS, COLS)      # BSQ shape = (bands, rows, cols) directly
    arr = arr.astype(np.float32) / 10000.0
    arr = np.clip(arr, 0, 1)
    np.save(out_path, arr)

# Convert all Landsat
landsat_dates = sorted(os.listdir(f'{CIA_DIR}/Landsat'))
print(f"Converting {len(landsat_dates)} Landsat dates...")
for date in tqdm(landsat_dates):
    date_path = f'{CIA_DIR}/Landsat/{date}'
    if not os.path.isdir(date_path):
        continue
    for fname in os.listdir(date_path):
        if fname.endswith('.bil'):
            in_path  = f'{date_path}/{fname}'
            out_path = f'{OUT_DIR}/Landsat/LAN_{date}.npy'
            convert_landsat(in_path, out_path)

# Convert all MODIS
modis_dates = sorted(os.listdir(f'{CIA_DIR}/MODIS'))
print(f"Converting {len(modis_dates)} MODIS dates...")
for date in tqdm(modis_dates):
    date_path = f'{CIA_DIR}/MODIS/{date}'
    if not os.path.isdir(date_path):
        continue
    for fname in os.listdir(date_path):
        if fname.endswith('.int'):
            in_path  = f'{date_path}/{fname}'
            out_path = f'{OUT_DIR}/MODIS/MOD_{date}.npy'
            convert_modis(in_path, out_path)

# Quick sanity check on one pair
print("\nSanity check:")
lan = np.load(f'{OUT_DIR}/Landsat/LAN_2001_281_08oct.npy')
mod = np.load(f'{OUT_DIR}/MODIS/MOD_2001_281_08oct.npy')
print(f"Landsat shape: {lan.shape}, min: {lan.min():.3f}, max: {lan.max():.3f}")
print(f"MODIS   shape: {mod.shape}, min: {mod.min():.3f}, max: {mod.max():.3f}")
print(f"Landsat band1 mean: {lan[0].mean():.3f}")
print(f"MODIS   band1 mean: {mod[0].mean():.3f}")
print("\nDone! Files saved to:", OUT_DIR)
