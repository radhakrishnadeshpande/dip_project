# dip_project

## Tentative pipeline (Pseudo code)
- img = load_img()
- img_sub = subtract_galaxy(img)
- edges = some_edge_detection(image_sub) // Sobel OR Canny
- acc = circular_hough_accumulator(edges) // Lensing artifacts are arcs and partial circles
- acc_map = max_over_radii(acc)
- acc_map = blurring or any other filtering
- Further Deep learning network??

---
# Gravitational Lensing Arc Detection Pipeline

A classical computer vision pipeline designed to detect and segment strong gravitational lensing arcs in astronomical images. This project utilizes image processing techniques including Adaptive Histogram Equalization (CLAHE), Hough Transforms, and radial candidate scoring to identify lensing artifacts without the need for deep learning.

## 📂 Project Structure

```text
dip_project/
├── python_files/
│   ├── lens_arc_detector.py    # Core pipeline logic and classes
│   ├── run_pipeline.py         # Main script to run detection on single images
│   ├── run_all.py              # Batch processing script for entire datasets
│   ├── run_abilation.py        # Script to run parameter sensitivity tests
│   ├── graph_plot.py           # Generates plots/graphs from ablation data
│   └── run_pipeline_org.py     # (Backup/Original version of pipeline)
├── outputs/ usp=sharing
│   ├── run_default/            # Standard outputs from the main pipeline
│   ├── exp_2/                  # Results from Experiment 2 configuration
│   ├── ablations/              # CSV data and images from parameter tuning
│   └── experiment_results/     # Final compiled results for the report
└── README.md
```
## 📁 Outputs

All output images, ablation datasets, and evaluation results are available here:

👉 [Google Drive Results Folder](https://drive.google.com/drive/folders/1npB5i4DHJS53sEfj8YLiTDGpPQbTbxIF?usp=sharing)


# **Possible Report Structure**

## 1. Introduction
- Explain gravitational lensing.
- Challenges: partial arcs, galaxy clutter, noise.
## 2. Background
- Image formation, optical distortion.
- Review of Hough, curvature estimation.
## 3. Method
- Preprocessing, edge, Hough, radial filtering pipeline.
## 4. Results
- Intermediate outputs: edge, accumulator, final arcs.
- Metrics: precision, recall, examples.
## 5. Conclusion