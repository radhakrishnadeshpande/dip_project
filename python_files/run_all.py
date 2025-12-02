import sys, os, csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# import your detector
sys.path.append(os.path.abspath(".."))
from src.main import detect_arcs_pipeline, asinh_stretch, apply_clahe, subtract_background
from src.main import generate_hough_accumulator

# ------------------------------------
# PATHS
# ------------------------------------
input_dir = Path("/Users/radhakrishnadeshpande/Downloads/dip_assignments/dip_project/images")
output_dir = Path("/Users/radhakrishnadeshpande/Downloads/dip_assignments/dip_project/outputs/run_default")
output_dir.mkdir(exist_ok=True)

csv_path = output_dir / "results.csv"

# ------------------------------------
# FIND IMAGES
# ------------------------------------
images = []
for ext in ["*.png", "*.jpg", "*.jpeg"]:
    images += list(input_dir.glob(ext))

print(f"[INFO] Found {len(images)} images")

# ------------------------------------
# CSV HEADER
# ------------------------------------
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "num_arcs", "best_score", "avg_score"])

    for img_path in images:
        img_name = img_path.stem

        try:
            # ---- run pipeline once ----
            merged, centre, overlay = detect_arcs_pipeline(
                img_path,
                show_debug=False,
                output_path=output_dir / f"{img_name}_overlay.png"
            )

            # ---- generate intermediate maps ----
            import cv2

            img_bgr = cv2.imread(str(img_path))
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) / 255.0

            preproc = apply_clahe(asinh_stretch(gray))
            preproc = subtract_background(preproc)

            hough_map, edges, _ = generate_hough_accumulator(preproc)

            # save intermediates
            cv2.imwrite(str(output_dir / f"{img_name}_preproc.png"), (preproc*255))
            cv2.imwrite(str(output_dir / f"{img_name}_edges.png"), (edges.astype(np.uint8)*255))
            cv2.imwrite(str(output_dir / f"{img_name}_hough.png"), (hough_map*255))

            # ---- write CSV ----
            scores = [c.score for c in merged]
            best = max(scores) if scores else 0
            avg = np.mean(scores) if scores else 0

            writer.writerow([img_path.name, len(merged), best, avg])

            print(f"[OK] {img_path.name} processed")

        except Exception as e:
            writer.writerow([img_path.name, "ERR", "ERR", "ERR"])
            print(f"[ERROR] {img_path.name}: {e}")

print("\n[INFO] CSV saved:", csv_path)


# ------------------------------------
# PLOTS
# ------------------------------------
df = pd.read_csv(csv_path)

plt.figure(figsize=(6,3))
df.plot(x="image", y="num_arcs", kind="bar")
plt.ylabel("Detected arcs")
plt.title("Arcs detected per image")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(output_dir / "plot_arcs.png", dpi=300)

plt.figure(figsize=(6,3))
df.plot(x="image", y="best_score", marker="o")
plt.ylabel("Best score")
plt.title("Best score per image")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(output_dir / "plot_score.png", dpi=300)

print("[DONE]")
