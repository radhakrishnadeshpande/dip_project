import sys, os, csv
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------
# import your detector exactly as is
# ------------------------------------
sys.path.append(os.path.abspath(".."))
from src.main import detect_arcs_pipeline


# ------------------------------------
# PATHS
# ------------------------------------
input_dir = Path("/Users/radhakrishnadeshpande/Downloads/dip_assignments/dip_project/images")
output_dir = Path("/Users/radhakrishnadeshpande/Downloads/dip_assignments/dip_project/outputs/exp_2")
output_dir.mkdir(exist_ok=True)

csv_path = output_dir / "results.csv"

# ------------------------------------
# FIND ALL IMAGES
# ------------------------------------
images = []
for ext in ["*.png", "*.jpg", "*.jpeg"]:
    images += list(input_dir.glob(ext))

print(f"[INFO] Found {len(images)} images")

# ------------------------------------
# CREATE CSV
# ------------------------------------
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "num_arcs", "best_score", "avg_score"])

    for img_path in images:
        img_name = img_path.stem
        out_path = output_dir / f"{img_name}_output.png"

        try:
            # -------------------------
            # detect using DEFAULTS
            # -------------------------
            merged, centre, overlay = detect_arcs_pipeline(
                img_path,
                show_debug=False,
                output_path=out_path
            )

            scores = [c.score for c in merged]
            best = max(scores) if scores else 0
            avg = np.mean(scores) if scores else 0

            writer.writerow([img_path.name, len(merged), best, avg])

            print(f"[OK] {img_path.name} -> saved {out_path.name}")

        except Exception as e:
            writer.writerow([img_path.name, "ERR", "ERR", "ERR"])
            print(f"[ERROR] {img_path.name}: {e}")

print("\n[INFO] CSV saved:", csv_path)


# ------------------------------------
# PLOTS
# ------------------------------------
df = pd.read_csv(csv_path)

# ---- 1. arcs per image ----
plt.figure(figsize=(6,3))
df.plot(x="image", y="num_arcs", kind="bar")
plt.ylabel("Detected arcs")
plt.title("Arcs detected per image")
plt.tight_layout()
plt.savefig(output_dir / "plot_arcs.png", dpi=300)

# ---- 2. best score per image ----
plt.figure(figsize=(6,3))
df.plot(x="image", y="best_score", marker="o")
plt.ylabel("Best score")
plt.title("Best score per image")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(output_dir / "plot_score.png", dpi=300)

print("[INFO] All plots saved in:", output_dir)
print("[DONE]")
