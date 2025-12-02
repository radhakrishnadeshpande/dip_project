import csv
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import sys, os
sys.path.append(os.path.abspath(".."))
from src.main import detect_arcs_pipeline

# ===========================
# CONFIGURATION
# ===========================
input_dir = Path("/Users/radhakrishnadeshpande/Downloads/dip_assignments/dip_project/images")
output_dir = Path("/Users/radhakrishnadeshpande/Downloads/dip_assignments/dip_project/outputs/exp_2")
output_dir.mkdir(exist_ok=True)

alphas = [0.05, 0.08, 0.12]
bg_methods = ["median", "gaussian", "morph_open"]

# ===========================
# FIND IMAGES
# ===========================
images = list(input_dir.glob("*.png")) + list(input_dir.glob("*.jpg")) + list(input_dir.glob("*.jpeg"))
print(f"[INFO] Found {len(images)} images")

# ===========================
# CSV FILE CREATE
# ===========================
csv_path = output_dir / "experiment_results.csv"
csv_header = ["image", "alpha", "bg_method", "num_arcs", "best_score", "avg_score"]

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(csv_header)

    # ===========================
    # MAIN LOOP
    # ===========================
    for img_path in images:
        img_name = img_path.stem

        for alpha in alphas:
            for bg in bg_methods:

                params = {
                    "asinh_scale": alpha,
                    "bg_method": bg,
                    "radii_range": (8, 80, 2),
                    "canny_sigma": 2.0,
                    "radial_std_thresh": 6.0,
                    "merge_dist": 30,
                    "topk": 6
                }

                out_file = f"{img_name}_a{alpha}_{bg}.png"
                out_path = output_dir / out_file

                try:
                    merged, centre, overlay = detect_arcs_pipeline(
                        img_path,
                        show_debug=False,
                        output_path=out_path,
                        params=params
                    )

                    scores = [c.score for c in merged]
                    best = max(scores) if scores else 0
                    avg = np.mean(scores) if scores else 0

                    writer.writerow([
                        img_path.name,
                        alpha,
                        bg,
                        len(merged),
                        best,
                        avg
                    ])

                    print(f"[OK] {img_path.name}  a={alpha} bg={bg} arcs={len(merged)}")

                except Exception as e:
                    writer.writerow([img_path.name, alpha, bg, "ERROR", "ERROR", "ERROR"])
                    print(f"[ERROR] {img_path.name} a={alpha} bg={bg} :: {e}")

print("[INFO] Finished experiments.")
print(f"[INFO] Results saved in: {csv_path}")

# ===========================
# PLOT RESULTS
# ===========================
print("[INFO] Generating plots ...")

df = pd.read_csv(csv_path)

# --------------------------------
# Plot 1: BG Method vs arcs
# --------------------------------
mean_arcs = df.groupby("bg_method")["num_arcs"].mean()

plt.figure(figsize=(5,3))
mean_arcs.plot(kind="bar")
plt.ylabel("Average Detected Arcs")
plt.title("Background Method Comparison")
plt.tight_layout()
plt.savefig(output_dir / "plot_bg_method.png", dpi=300)

# --------------------------------
# Plot 2: Alpha vs arcs
# --------------------------------
mean_alpha = df.groupby("alpha")["num_arcs"].mean()

plt.figure(figsize=(5,3))
mean_alpha.plot(marker="o")
plt.ylabel("Average Detected Arcs")
plt.xlabel("α (asinh scale)")
plt.title("Effect of Image Stretch")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(output_dir / "plot_alpha.png", dpi=300)

# --------------------------------
# Plot 3: Heatmap
# --------------------------------
pivot = df.pivot_table(
    index="alpha",
    columns="bg_method",
    values="num_arcs"
)

plt.figure(figsize=(6,4))
plt.imshow(pivot, cmap="viridis")
plt.colorbar(label="# arcs detected")
plt.xticks(range(len(pivot.columns)), pivot.columns)
plt.yticks(range(len(pivot.index)), pivot.index)
plt.title("Detection Heatmap")
plt.tight_layout()
plt.savefig(output_dir / "plot_heatmap.png", dpi=300)

print("[INFO] Plots saved.")
