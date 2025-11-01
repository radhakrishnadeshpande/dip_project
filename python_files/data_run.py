import os
import pandas as pd
import requests
import time
import random

# ============================
# CONFIGURATION
# ============================
OUTPUT_DIR = "sdss_galaxies"
CUTOUT_URL = "https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"
IMAGE_SCALE = 0.4   # arcsec/pixel
IMAGE_SIZE = 512    # pixels (width & height)
SLEEP_TIME = 0.3    # seconds between downloads (adjust to avoid throttling)
MAX_IMAGES = 10000  # total number of images to save

# ============================
# LOAD OR GENERATE COORDINATES
# ============================
# Option A: Load from CSV (if you already have galaxy coordinates)
# df = pd.read_csv("galaxy_coords.csv")

# Option B: Generate random sky positions (for testing)
# (RA: 0–360°, DEC: –5° to +5° for a narrow strip)
data = [{"ra": random.uniform(0, 360), "dec": random.uniform(-5, 5)} for _ in range(MAX_IMAGES)]
df = pd.DataFrame(data)

# ============================
# DOWNLOAD IMAGES
# ============================
os.makedirs(OUTPUT_DIR, exist_ok=True)

for i, row in df.iterrows():
    ra, dec = row["ra"], row["dec"]
    filename = f"galaxy_{i+1:05d}_ra{ra:.3f}_dec{dec:.3f}.jpg"
    filepath = os.path.join(OUTPUT_DIR, filename)

    # Skip if already downloaded
    if os.path.exists(filepath):
        continue

    params = {
        "ra": ra,
        "dec": dec,
        "scale": IMAGE_SCALE,
        "width": IMAGE_SIZE,
        "height": IMAGE_SIZE,
    }

    try:
        r = requests.get(CUTOUT_URL, params=params, timeout=30)
        r.raise_for_status()

        with open(filepath, "wb") as f:
            f.write(r.content)

        print(f"✅ [{i+1}/{MAX_IMAGES}] Saved {filename}")
        time.sleep(SLEEP_TIME)

    except Exception as e:
        print(f"❌ [{i+1}] Failed for RA={ra}, DEC={dec}: {e}")
