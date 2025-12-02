import os, sys, csv
from pathlib import Path
import numpy as np
sys.path.append(os.path.abspath(".."))
from src.main import detect_arcs_pipeline, asinh_stretch, apply_clahe, subtract_background
from src.main import generate_hough_accumulator


ABLATIONS = {
    "full":      {"clahe": True,  "hough": True,  "bg": True},
    "no_clahe":  {"clahe": False, "hough": True,  "bg": True},
    "no_hough":  {"clahe": True,  "hough": False, "bg": True},
    "no_bg":     {"clahe": True,  "hough": True,  "bg": False},
}

def ablation_params(config):
    p = {}
    if not config["clahe"]:
        p["clahe"] = False
    if not config["bg"]:
        p["skip_bg"] = True
    if not config["hough"]:
        p["skip_hough"] = True
    return p

input_dir  = Path("/Users/radhakrishnadeshpande/Downloads/dip_assignments/dip_project/images")
output_dir = Path("/Users/radhakrishnadeshpande/Downloads/dip_assignments/dip_project/outputs/ablations")
output_dir.mkdir(exist_ok=True)

csv_path = output_dir / "ablation_results.csv"

images = []
for e in ["*.png","*.jpg","*.jpeg"]:
    images += list(input_dir.glob(e))

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image","setup","num_arcs","best","avg"])

    for img in images:
        for setup, cfg in ABLATIONS.items():

            params = ablation_params(cfg)
            out_dir = (output_dir / setup)
            out_dir.mkdir(exist_ok=True)
            out_path = out_dir / f"{img.stem}.png"

            merged, centre, overlay = detect_arcs_pipeline(
                img,
                show_debug=False,
                output_path=out_path,
                params=params
            )

            scores = [c.score for c in merged]
            best = max(scores) if scores else 0
            avg  = np.mean(scores) if scores else 0

            writer.writerow([img.name, setup, len(merged), best, avg])

            print(f"[OK] {img.name} [{setup}]")

print("[DONE] Results:", csv_path)
