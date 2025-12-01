"""
lens_arc_detector.py

Classical image-processing pipeline for gravitational lensing arc detection.

Usage:
    python main.py --input path/to/image.png --output out.png

Dependencies:
    pip install numpy opencv-python scikit-image matplotlib
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
from skimage.feature import canny
from skimage.transform import hough_circle, hough_circle_peaks
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple

# --------------------------
# Utility / preprocessing
# --------------------------
def asinh_stretch(img, scale=0.1):
    """Asinh stretch for astronomical dynamic-range compression."""
    return np.arcsinh(img * scale) / np.arcsinh(scale)

def apply_clahe(img, clipLimit=2.0, tileGridSize=(8,8)):
    """Apply CLAHE (adaptive histogram equalization) to a float image in [0,1].
    Returns float image in [0,1]."""
    # convert to 8-bit
    img_u8 = np.clip((normalize01(img) * 255.0).astype(np.uint8), 0, 255)
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    res = clahe.apply(img_u8)
    return res.astype(np.float32) / 255.0

def normalize01(img):
    img_min, img_max = img.min(), img.max()
    if img_max - img_min < 1e-8:
        return np.zeros_like(img)
    return (img - img_min) / (img_max - img_min)

def estimate_background(img, method="median", kernel_size=51):
    """Estimate smooth background with median blur or morphological opening."""
    if method == "median":
        bg = cv2.medianBlur((img * 255).astype(np.uint8), kernel_size)
        return bg.astype(np.float32) / 255.0
    elif method == "gaussian":
        bg = cv2.GaussianBlur(img, (kernel_size, kernel_size), kernel_size / 3)
        return bg
    elif method == "morph_open":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        opened = cv2.morphologyEx((img * 255).astype(np.uint8), cv2.MORPH_OPEN, kernel)
        return opened.astype(np.float32) / 255.0
    else:
        raise ValueError("Unknown background method")

def subtract_background(img, method="median", kernel_size=51):
    bg = estimate_background(img, method=method, kernel_size=kernel_size)
    res = img - bg
    return normalize01(res)

# --------------------------
# Hough accumulator generation
# --------------------------
def generate_hough_accumulator(img_gray, radii_range=(10, 80, 2), canny_sigma=2.0):
    """
    Create a Hough accumulator map using circular Hough transform.
    img_gray: float image in [0,1]
    radii_range: (start, stop, step) in pixels
    Returns: accumulator map normalized to [0,1]
    """
    raw_edges = canny(img_gray, sigma=canny_sigma)
    edges_uint8 = (raw_edges.astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges_closed = cv2.morphologyEx(edges_uint8, cv2.MORPH_CLOSE, kernel)
    edges_closed = cv2.dilate(edges_closed, kernel, iterations=1)
    edges = (edges_closed > 0)
    hough_radii = np.arange(*radii_range)
    if len(hough_radii) == 0:
        raise ValueError("Empty radii range")
    # Run Hough for the radii
    hough_res = hough_circle(edges, hough_radii)
    # Max projection over radii to get 2D evidence map
    acc = np.max(hough_res, axis=0).astype(np.float32)
    # Smooth and normalize
    acc_smooth = gaussian_filter(acc, sigma=2)
    acc_norm = normalize01(acc_smooth)
    # also extract peaks (explicit (x,y,r) proposals) so we can build a full ring mask
    try:
        accums, cx, cy, radii = hough_circle_peaks(hough_res, hough_radii, total_num_peaks=12)
        peaks: List[Dict[str, float]] = []
        for a, x, y, r in zip(accums, cx, cy, radii):
            peaks.append({"cx": float(x), "cy": float(y), "r": float(r), "score": float(a)})
    except Exception:
        peaks = []
    return acc_norm, edges, peaks


def build_ring_mask_from_peaks(img_gray: np.ndarray, peaks: List[Dict[str, float]], edges: np.ndarray,
                               tol: int = 6, edge_frac_thresh: float = 0.02) -> np.ndarray:
    """Given hough peaks, construct an annulus mask for each peak and fill gaps
    using morphological closing/dilation. Select peaks whose annulus has sufficient
    edge support (edge density > edge_frac_thresh)."""
    h, w = img_gray.shape
    ring_mask = np.zeros((h, w), dtype=np.uint8)
    if len(peaks) == 0:
        return ring_mask.astype(bool)

    yy, xx = np.mgrid[0:h, 0:w]
    for p in peaks:
        cx, cy, r = p["cx"], p["cy"], p["r"]
        # annulus mask
        dist = np.hypot(xx - cx, yy - cy)
        ann_mask = (dist >= (r - tol)) & (dist <= (r + tol))
        ann_edges = np.logical_and(edges, ann_mask)
        # edge support fraction
        support = ann_edges.sum() / max(1.0, ann_mask.sum())
        if support < edge_frac_thresh:
            # not enough edge support -> skip
            continue
        # fill gaps: start from ann_edges, close and dilate to form continuous annulus
        ann_u8 = (ann_edges.astype(np.uint8) * 255)
        # small closing followed by larger dilation to join fragments
        k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        filled = cv2.morphologyEx(ann_u8, cv2.MORPH_CLOSE, k1)
        filled = cv2.dilate(filled, k2, iterations=1)
        # optionally fill small holes (morphological closing twice)
        filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, k1)
        ring_mask = np.logical_or(ring_mask.astype(bool), filled.astype(bool)).astype(np.uint8)

    return ring_mask.astype(bool)

# --------------------------
# Contour extraction & arc fitting
# --------------------------
def find_contours_from_edges(edges):
    """Convert boolean edges to OpenCV contours (list of np arrays)."""
    edges_uint8 = (edges.astype(np.uint8) * 255)
    # Find connected edge components, then extract contours
    contours, _ = cv2.findContours(edges_uint8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return contours

def contour_length(contour):
    return cv2.arcLength(contour, closed=False)

def fit_circle_least_squares(points):
    """
    Fit circle to 2D points (Nx2) using algebraic least squares.
    Returns (xc, yc, r) or None if degenerate.
    """
    x = points[:, 0].astype(np.float64)
    y = points[:, 1].astype(np.float64)
    A = np.column_stack([2*x, 2*y, np.ones_like(x)])
    b = x**2 + y**2
    # Solve A p = b
    try:
        p, *_ = np.linalg.lstsq(A, b, rcond=None)
        xc, yc, c = p
        r = np.sqrt(xc**2 + yc**2 + c)
        return float(xc), float(yc), float(r)
    except np.linalg.LinAlgError:
        return None

def curvature_from_radius(r):
    return 1.0 / (r + 1e-12)

# --------------------------
# Radial / photometric scoring
# --------------------------
def radial_alignment_score(contour, center):
    pts = contour.reshape(-1, 2).astype(np.float32)
    dists = np.linalg.norm(pts - np.array(center)[None, :], axis=1)
    return float(np.std(dists)), float(np.mean(dists))

def mean_intensity_along_contour(img, contour, width=3):
    """Sample mean intensity in a small band around contour."""
    mask = np.zeros_like(img, dtype=np.uint8)
    cv2.drawContours(mask, [contour.astype(np.int32)], -1, color=255, thickness=width)
    vals = img[mask.astype(bool)]
    if vals.size == 0:
        return 0.0
    return float(np.mean(vals)), float(np.std(vals))

# --------------------------
# Candidate scoring & filtering
# --------------------------
class ArcCandidate:
    def __init__(self, contour, center_fit=None, radius_fit=None, length=None, radial_std=None, radial_mean=None, intensity_mean=None):
        self.contour = contour
        self.center_fit = center_fit
        self.radius_fit = radius_fit
        self.length = length
        self.radial_std = radial_std
        self.radial_mean = radial_mean
        self.intensity_mean = intensity_mean
        self.score = 0.0

    def to_dict(self):
        return {
            "center_fit": self.center_fit,
            "radius_fit": self.radius_fit,
            "length": self.length,
            "radial_std": self.radial_std,
            "radial_mean": self.radial_mean,
            "intensity_mean": self.intensity_mean,
            "score": self.score
        }

def extract_arc_candidates(img_gray, edges, hough_map, min_length=30, max_length=2000,
                           radial_std_thresh=5.0, centre=None):
    """
    Find contours on edges, fit circles, compute radial alignment and intensity,
    and return filtered candidates.
    centre: (x,y) approximate galaxy center for radial checks. If None, use brightest pixel.
    """
    contours = find_contours_from_edges(edges)
    candidates = []
    h, w = img_gray.shape

    if centre is None:
        # approximate centre as brightest pixel after smoothing
        smooth = cv2.GaussianBlur(img_gray, (31, 31), 10)
        ymx, xmx = np.unravel_index(np.argmax(smooth), smooth.shape)
        centre = (float(xmx), float(ymx))

    for cnt in contours:
        length = contour_length(cnt)
        if length < min_length or length > max_length:
            continue

        pts = cnt.reshape(-1, 2)
        # Fit a circle to the contour
        fit = fit_circle_least_squares(pts)
        center_fit = None
        radius_fit = None
        if fit is not None:
            cx, cy, r = fit
            center_fit = (cx, cy)
            radius_fit = float(r)

        radial_std, radial_mean = radial_alignment_score(cnt, centre)
        intensity_mean, intensity_std = mean_intensity_along_contour(img_gray, cnt, width=3)
        # Hough evidence score: average hough map values along contour
        mask = np.zeros_like(hough_map, dtype=np.uint8)
        cv2.drawContours(mask, [cnt.astype(np.int32)], -1, color=255, thickness=1)
        hough_evidence = np.mean(hough_map[mask.astype(bool)]) if mask.sum() > 0 else 0.0

        cand = ArcCandidate(
            contour=cnt,
            center_fit=center_fit,
            radius_fit=radius_fit,
            length=length,
            radial_std=radial_std,
            radial_mean=radial_mean,
            intensity_mean=intensity_mean
        )

        # Heuristic scoring
        # Lower radial_std -> better (more concentric). Higher length & hough_evidence -> better.
        # Penalize candidates with huge radial_std
        score = 0.0
        score += max(0.0, (100.0 - radial_std)) * 0.5  # prefer small radial std (in px)
        score += min(length / 100.0, 5.0) * 0.3
        score += hough_evidence * 10.0
        # intensity mean helps weed out very faint noise; encourage moderate intensity
        score += np.tanh(intensity_mean * 5.0) * 2.0

        cand.score = float(score)
        # Simple filter thresholds
        if radial_std <= radial_std_thresh and hough_evidence > 0.01:
            candidates.append(cand)
    # Sort by score desc
    candidates = sorted(candidates, key=lambda c: c.score, reverse=True)
    return candidates, centre


# --------------------------
# Merge overlapping/adjacent arcs
# --------------------------
def merge_candidates(candidates, angle_gap_thresh_deg=15, dist_thresh=20):
    """
    Basic merging: if two contours are close and their fitted radii/centers similar, merge.
    We'll return the top non-overlapping candidates.
    """
    kept = []
    used = [False] * len(candidates)

    for i, ci in enumerate(candidates):
        if used[i]:
            continue
        merged = ci
        used[i] = True
        for j in range(i + 1, len(candidates)):
            if used[j]:
                continue
            cj = candidates[j]
            # compute bounding boxes separation
            bb_i = cv2.boundingRect(ci.contour)
            bb_j = cv2.boundingRect(cj.contour)
            center_i = (bb_i[0] + bb_i[2] / 2.0, bb_i[1] + bb_i[3] / 2.0)
            center_j = (bb_j[0] + bb_j[2] / 2.0, bb_j[1] + bb_j[3] / 2.0)
            d = np.linalg.norm(np.array(center_i) - np.array(center_j))
            if d < dist_thresh:
                # merge by concatenating contours and recomputing basic fields
                merged_contour = np.vstack([merged.contour, cj.contour])
                merged = ArcCandidate(contour=merged_contour,
                                      center_fit=merged.center_fit,
                                      radius_fit=merged.radius_fit,
                                      length=merged.length + cj.length,
                                      radial_std=min(merged.radial_std, cj.radial_std),
                                      radial_mean=(merged.radial_mean + cj.radial_mean) / 2.0,
                                      intensity_mean=(merged.intensity_mean + cj.intensity_mean) / 2.0)
                merged.score = max(merged.score, cj.score) + 1.0
                used[j] = True
        kept.append(merged)
    # sort final
    kept = sorted(kept, key=lambda c: c.score, reverse=True)
    return kept


# --------------------------
# Visualization helpers
# --------------------------
def draw_candidates_overlay(img_rgb, candidates, debug_topk=6):
    out = img_rgb.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, cand in enumerate(candidates[:debug_topk]):
        color = (0, int(255 - i * 30), int(50 + i * 30))
        cv2.drawContours(out, [cand.contour.astype(np.int32)], -1, color, thickness=2)
        if cand.center_fit is not None and cand.radius_fit is not None:
            cx, cy = int(round(cand.center_fit[0])), int(round(cand.center_fit[1]))
            r = int(round(cand.radius_fit))
            cv2.circle(out, (cx, cy), r, color, 1)
        # label with score
        bb = cv2.boundingRect(cand.contour)
        cv2.putText(out, f"{cand.score:.1f}", (bb[0], max(0, bb[1]-5)), font, 0.4, color, 1, cv2.LINE_AA)
    return out


def show_debug_grid(original, preprocessed, edges, hough_map, overlay, figsize=(12, 8)):
    fig, axs = plt.subplots(2, 3, figsize=figsize)
    axs = axs.ravel()
    axs[0].imshow(original, cmap="gray")
    axs[0].set_title("Original")
    axs[1].imshow(preprocessed, cmap="gray")
    axs[1].set_title("Preprocessed (bg sub)")
    axs[2].imshow(edges, cmap="gray")
    axs[2].set_title("Edges")
    axs[3].imshow(hough_map, cmap="inferno")
    axs[3].set_title("Hough accumulator")
    axs[4].imshow(overlay[..., ::-1])  # BGR->RGB
    axs[4].set_title("Detected candidates")
    axs[5].axis("off")
    for ax in axs:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


# --------------------------
# Main pipeline
# --------------------------
def detect_arcs_pipeline(img_path, show_debug=False, output_path=None, params=None):
    """
    Run pipeline on one image and optionally save visualizations.
    params: dict to override thresholds
    """
    if params is None:
        params = {}
    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read {img_path}")
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # Preprocess: dynamic stretch + background subtraction
    stretched = asinh_stretch(img_gray, scale=params.get("asinh_scale", 0.08))
    stretched = apply_clahe(stretched, clipLimit=2.0, tileGridSize=(8, 8))
    preproc = subtract_background(stretched, method=params.get("bg_method", "median"),
                                  kernel_size=params.get("bg_kernel", 51))

    # Hough accumulator + edges
    radii_args = params.get("radii_range", (8, 80, 2))
    hough_map, edges, peaks = generate_hough_accumulator(preproc, radii_range=radii_args,
                                                         canny_sigma=params.get("canny_sigma", 2.0))

    # Build a full ring mask from hough peaks: annulus masks + morphological filling
    ring_mask = build_ring_mask_from_peaks(preproc, peaks, edges,
                                          tol=params.get("ring_tol", 6),
                                          edge_frac_thresh=params.get("ring_edge_frac", 0.02))

    # Extract arc candidates
    candidates, centre = extract_arc_candidates(
        preproc,
        edges,
        hough_map,
        min_length=params.get("min_length", 30),
        max_length=params.get("max_length", 2000),
        radial_std_thresh=params.get("radial_std_thresh", 6.0),
        centre=None
    )

    # Merge and filter
    merged = merge_candidates(candidates, dist_thresh=params.get("merge_dist", 30))

    # Visual overlay
    overlay = draw_candidates_overlay(img_bgr, merged, debug_topk=params.get("topk", 6))

    # Blend ring mask into overlay (green translucent fill) so entire ring is highlighted
    if ring_mask is not None and ring_mask.sum() > 0:
        color = np.zeros_like(overlay, dtype=np.uint8)
        color[:] = (0, 220, 80)  # green-ish
        mask3 = np.repeat(ring_mask[:, :, None], 3, axis=2)
        # linear blend: overlay = alpha*color + (1-alpha)*overlay for mask pixels
        alpha = 0.6
        overlay = np.where(mask3, (overlay * (1 - alpha) + (color * alpha)).astype(np.uint8), overlay)

    if show_debug:
        show_debug_grid(img_gray, preproc, edges, hough_map, overlay)

    if output_path:
        cv2.imwrite(str(output_path), overlay)

    # Return top candidates and center
    return merged, centre, overlay


# --------------------------
# CLI
# --------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Input image path (PNG/JPG)")
    p.add_argument("--output", required=False, help="Output overlay image path")
    p.add_argument("--show", action="store_true", help="Show debug matplotlib grid")
    return p.parse_args()


def main():
    args = parse_args()
    out_path = args.output if args.output else None
    merged, centre, overlay = detect_arcs_pipeline(args.input, show_debug=args.show, output_path=out_path)
    print(f"Detected {len(merged)} candidate arcs (top 6 shown).")
    for i, c in enumerate(merged[:6]):
        print(f"#{i+1}: score={c.score:.2f}, length={c.length:.1f}, radial_std={c.radial_std:.2f}, radius_fit={c.radius_fit}")
    if not args.show and out_path:
        print(f"Overlay saved to {out_path}")
    elif not args.show:
        # show overlay simply with OpenCV window
        cv2.imshow("overlay", overlay)
        print("Press any key on the image window to exit.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
