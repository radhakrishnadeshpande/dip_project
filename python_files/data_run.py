import os
import urllib.request

def download(url, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    filename = os.path.join(out_dir, url.split("/")[-1])
    print(f"Downloading → {filename}")

    try:
        urllib.request.urlretrieve(url, filename)
        print("✔ Success")
    except Exception as e:
        print("❌ Failed:", url)
        print("Error:", e)


# -----------------------------
# 1. HST GRAVITATIONAL LENS GALLERY
# -----------------------------
download(
    "https://archive.stsci.edu/pub/hst/gallery/lensing/lensing_images.zip",
    "hst"
)

# -----------------------------
# 2. KAGGLE STRONG LENSING (Mirror)
# -----------------------------
download(
    "https://storage.googleapis.com/kaggle-data-sets/476736/997491/compressed/strong_lensing.zip",
    "kaggle"
)

# -----------------------------
# 3. Euclid Simulated Lenses (1k)
# -----------------------------
download(
    "https://hedam.lam.fr/psqlod/files/euclid_lenses_1k.zip",
    "euclid"
)

# -----------------------------
# 4. CFHTLenS Arc Candidates
# -----------------------------
download(
    "http://www.cfhtlens.org/sites/default/files/CFHTLenS_Images/CFHTLenS_Arc_Candidates.zip",
    "cfhtlens"
)

print("\n🎉 ALL DOWNLOADS COMPLETE!")
