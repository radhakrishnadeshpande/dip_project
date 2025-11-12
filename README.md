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