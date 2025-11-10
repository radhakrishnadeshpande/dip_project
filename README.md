# dip_project

## Tentative pipeline (Pseudo code)
- img = load_img()
- img_sub = subtract_galaxy(img)
- edges = some_edge_detection(image_sub) // Sobel OR Canny
- acc = circular_hough_accumulator(edges) // Lensing artifacts are arcs and partial circles
- acc_map = max_over_radii(acc)
- acc_map = blurring or any other filtering
- Further Deep learning network??