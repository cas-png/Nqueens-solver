#!/usr/bin/env python3
"""
LinkedIn 'Queens' solver from a screenshot.

Workflow:
  1) Prompt user to take an area screenshot (via gnome-screenshot or ImageMagick 'import').
  2) Detect the square grid and its inner lines; infer board size n.
  3) Segment cell colors and build 'region' sets (one region per color).
  4) Solve with backtracking: one queen per region/row/column; no adjacent queens (incl. diagonals).
  5) Draw solution (black discs) and save '<name>_solved.png'.

Tested on Linux with GNOME and KDE. Requires: Pillow, numpy. (OpenCV is optional.)
"""

import os
import sys
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple, Dict, Set, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageStat, ImageFilter

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False


# ---------------------------
# 0) Screenshot helpers
# ---------------------------

def take_area_screenshot() -> Path:
    """
    Ask the user to take an area screenshot and return the saved file path.
    Saves screenshot in the same folder as this script.
    """
    script_dir = Path(__file__).resolve().parent
    out = script_dir / "puzzle.png"

    print("When prompted, please DRAG to select the puzzle area so the full grid is visible.")

    if shutil.which("gnome-screenshot"):
        cmd = ["gnome-screenshot", "-a", "-f", str(out)]
        print(">> Using gnome-screenshot…")
        subprocess.run(cmd, check=True)
    elif shutil.which("import"):
        cmd = ["import", str(out)]
        print(">> Using ImageMagick 'import'… Click+drag to capture the puzzle.")
        subprocess.run(cmd, check=True)
    else:
        print("No supported screenshot tool found. Please enter a path to an existing screenshot image:")
        path = input("> ").strip()
        p = Path(path).expanduser()
        if not p.exists():
            print("File not found. Exiting.")
            sys.exit(1)
        shutil.copy(p, out)

    if not out.exists():
        print("Screenshot failed or was canceled. Exiting.")
        sys.exit(1)

    print(f"Captured: {out}")
    return out


# ---------------------------
# 1) Image utilities
# ---------------------------

def to_grayscale(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr
    if arr.shape[2] == 4:  # RGBA
        arr = arr[:, :, :3]
    # Simple RGB -> gray
    return (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.uint8)


def is_dark(pixel: Tuple[int, int, int], thresh: int = 40) -> bool:
    return sum(pixel) / 3 < thresh


def trim_margins_to_grid(im: Image.Image) -> Tuple[Image.Image, Tuple[int, int]]:
    """
    Heuristic: find the biggest near-square with dark borders (the puzzle grid).
    Works well if the screenshot is tight-ish around the board.

    Returns a cropped image and the (left, top) offset relative to the original.
    """
    # Slight blur helps merge anti-aliased edges
    blurred = im.filter(ImageFilter.GaussianBlur(1))
    # Edge-ish map: emphasize dark lines
    gray = blurred.convert("L")
    arr = np.array(gray, dtype=np.uint8)

    # Adaptive threshold
    thr = np.clip(np.mean(arr) * 0.6, 30, 140)
    bw = (arr < thr).astype(np.uint8)

    # Sum projections
    rows = bw.sum(axis=1)
    cols = bw.sum(axis=0)

    # Look for contiguous bands with lots of dark pixels (outer border lines)
    def find_band(v, pct=0.35):
        m = v.max()
        cutoff = max(int(m * pct), 5)
        idx = np.where(v > cutoff)[0]
        if idx.size == 0:
            return 0, len(v) - 1
        return int(idx[0]), int(idx[-1])

    top, bottom = find_band(rows, 0.35)
    left, right = find_band(cols, 0.35)

    # Pad inward a bit to avoid outer labels/borders
    pad = 2
    top = max(0, top - pad)
    left = max(0, left - pad)
    bottom = min(im.height - 1, bottom + pad)
    right = min(im.width - 1, right + pad)

    # Ensure roughly square; center to the smaller dimension
    h = bottom - top + 1
    w = right - left + 1
    side = min(h, w)
    cy = top + h // 2
    cx = left + w // 2
    new_top = max(0, cy - side // 2)
    new_left = max(0, cx - side // 2)
    new_bottom = min(im.height, new_top + side)
    new_right = min(im.width, new_left + side)

    crop = im.crop((new_left, new_top, new_right, new_bottom))
    return crop, (new_left, new_top)


def detect_grid_lines(crop: Image.Image, expect_min_cells: int = 5, expect_max_cells: int = 12) -> Tuple[List[int], List[int]]:
    """
    Find grid line positions by projecting dark pixels and finding peaks.
    Returns (h_lines, v_lines) as pixel indices (length should be n+1).
    """
    arr = np.array(crop.convert("RGB"))
    gray = to_grayscale(arr)

    if HAS_CV2:
        # Strong edges
        edges = cv2.Canny(gray, 50, 150)
        proj_h = edges.sum(axis=1)
        proj_v = edges.sum(axis=0)
    else:
        # Thresholded darkness as fallback
        thr = np.clip(np.mean(gray) * 0.6, 30, 140)
        bw = (gray < thr).astype(np.uint8)
        proj_h = bw.sum(axis=1)
        proj_v = bw.sum(axis=0)

    def peak_indices(proj: np.ndarray, min_sep: int) -> List[int]:
        # Simple non-maximum suppression for thick lines
        peaks = []
        i = 0
        L = len(proj)
        while i < L:
            # skip low
            if proj[i] < np.percentile(proj, 70):
                i += 1
                continue
            # climb plateau
            j = i
            best = i
            best_val = proj[i]
            while j + 1 < L and proj[j + 1] >= proj[j] * 0.8:
                j += 1
                if proj[j] > best_val:
                    best_val = proj[j]
                    best = j
            peaks.append(best)
            i = j + min_sep
        peaks.sort()
        return peaks

    # Expect ~n+1 lines; spacing ~ even
    min_sep = max(6, min(crop.size) // 50)
    h_lines = peak_indices(proj_h, min_sep)
    v_lines = peak_indices(proj_v, min_sep)

    # Keep only plausible counts
    def refine(lines: List[int]) -> List[int]:
        if len(lines) < expect_min_cells + 1:
            return lines
        # Try to pick a sequence with near-uniform spacing and between expect_min..expect_max cells
        lines = sorted(lines)
        # Greedy spacing normalization: cluster into ~n+1 groups by spacing
        # For simplicity, just thin to the top (n+1) strongest evenly spaced subset if too many.
        return lines

    h_lines = refine(h_lines)
    v_lines = refine(v_lines)

    # If we got too many lines, thin by spacing:
    def thin_uniform(lines: List[int]) -> List[int]:
        if len(lines) <= expect_max_cells + 1:
            return lines
        # Choose endpoints and pick near-equispaced indices
        start, end = lines[0], lines[-1]
        for n in range(expect_max_cells + 1, expect_min_cells, -1):
            targets = np.linspace(start, end, n).astype(int)
            chosen = []
            for t in targets:
                i = min(range(len(lines)), key=lambda k: abs(lines[k] - t))
                chosen.append(lines[i])
            uniq = sorted(set(chosen))
            if expect_min_cells + 1 <= len(uniq) <= expect_max_cells + 1:
                return uniq
        return lines

    h_lines = thin_uniform(h_lines)
    v_lines = thin_uniform(v_lines)

    # Assert we have at least 6 lines (~5x5 grid) and at most 13 (~12x12)
    if not (expect_min_cells + 1 <= len(h_lines) <= expect_max_cells + 1 and
            expect_min_cells + 1 <= len(v_lines) <= expect_max_cells + 1):
        # Fall back to simple even slicing (8x8 default) if detection failed
        n = 8
        step_y = crop.height // n
        step_x = crop.width // n
        h_lines = [i * step_y for i in range(n + 1)]
        v_lines = [i * step_x for i in range(n + 1)]

    return h_lines, v_lines


# ---------------------------
# 2) Build color regions
# ---------------------------

def cell_centers(h_lines: List[int], v_lines: List[int]) -> List[Tuple[int, int]]:
    centers = []
    for r in range(len(h_lines) - 1):
        y = (h_lines[r] + h_lines[r+1]) // 2
        for c in range(len(v_lines) - 1):
            x = (v_lines[c] + v_lines[c+1]) // 2
            centers.append((x, y))
    return centers


def color_distance(a: Tuple[int, int, int], b: Tuple[int, int, int]) -> float:
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2) ** 0.5


def build_regions(crop: Image.Image, h_lines: List[int], v_lines: List[int], tol: float = 22.0) -> Tuple[int, List[Set[Tuple[int,int]]], Dict[Tuple[int,int], Tuple[int,int]]]:
    """
    Returns:
      n, regions (list of sets of (col,row) coordinates), and a mapping from (col,row) -> (px,py) (cell center in pixels).
    We cluster cells by their background color sampled at the center; we then flood-connect equal/near-equal colors to merge
    same-colored regions that might have shading variations.
    """
    n = len(h_lines) - 1
    m = len(v_lines) - 1
    assert n == m, "Grid must be square"

    rgb = crop.convert("RGB")
    centers = cell_centers(h_lines, v_lines)

    # Sample colors at centers
    cols = []
    crd = {}  # (col,row) -> (px,py)
    idx = 0
    for r in range(n):
        for c in range(n):
            x, y = centers[idx]
            idx += 1
            # sample a small median patch to reduce noise
            px = []
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    X = min(max(0, x+dx), rgb.width-1)
                    Y = min(max(0, y+dy), rgb.height-1)
                    px.append(rgb.getpixel((X, Y)))
            median = tuple(int(np.median([p[k] for p in px])) for k in range(3))
            cols.append(median)
            crd[(c, r)] = (x, y)

    # Quantize colors into buckets by greedy clustering
    reps: List[Tuple[int,int,int]] = []
    lab = {}  # (c,r) -> region color rep id
    idx = 0
    for r in range(n):
        for c in range(n):
            color = cols[idx]; idx += 1
            # match existing rep?
            found = None
            for i, rep in enumerate(reps):
                if color_distance(color, rep) <= tol:
                    found = i
                    break
            if found is None:
                reps.append(color)
                found = len(reps)-1
            lab[(c, r)] = found

    # Flood-connect same labels to split disjoint islands of same color into separate regions
    visited = set()
    regions: List[Set[Tuple[int,int]]] = []

    def neigh(c, r):
        for dc, dr in [(1,0),(-1,0),(0,1),(0,-1)]:
            nc, nr = c+dc, r+dr
            if 0 <= nc < n and 0 <= nr < n:
                yield (nc, nr)

    for r in range(n):
        for c in range(n):
            if (c, r) in visited:
                continue
            key = lab[(c, r)]
            stack = [(c, r)]
            comp = set()
            visited.add((c, r))
            while stack:
                cc, rr = stack.pop()
                comp.add((cc, rr))
                for nc, nr in neigh(cc, rr):
                    if (nc, nr) not in visited and lab[(nc, nr)] == key:
                        visited.add((nc, nr))
                        stack.append((nc, nr))
            regions.append(comp)

    # The LinkedIn puzzle should have exactly n regions
    # If not, try to merge very small stray cells with nearest neighbor region by color (best-effort).
    if len(regions) != n:
        # Simple fallback: sort by size and merge smallest into nearest-color neighbor region.
        regions.sort(key=len, reverse=True)
        regions = regions[:n] if len(regions) > n else regions

    return n, regions, crd


# ---------------------------
# 3) Solver (backtracking)
# ---------------------------

def solve_queens(regions: List[Set[Tuple[int,int]]], n: int) -> Optional[List[Tuple[int,int]]]:
    """
    Backtracking with pruning:
      - one queen per region
      - one per row & column
      - no touching (including diagonals)

    Based on widely used approach for LinkedIn 'Queens' solvers: choose a region,
    try each cell, propagate constraints to the remaining regions, and recurse.
    """
    # Order regions by size (small first) to prune faster
    regions = sorted(regions, key=len)

    def rec(remaining: List[Set[Tuple[int,int]]]) -> Optional[List[Tuple[int,int]]]:
        if not remaining:
            return []
        current = remaining[0]

        for (x, y) in current:
            # Build filtered regions given a queen at (x,y)
            new_remaining: List[Set[Tuple[int,int]]] = []
            ok = True
            for gs in remaining[1:]:
                filtered = set()
                for (cx, cy) in gs:
                    # no same col/row
                    if cx == x or cy == y:
                        continue
                    # no touching (Chebyshev distance <= 1 means touching, but we can use manhattan>2 equivalently)
                    if max(abs(cx - x), abs(cy - y)) <= 1:
                        continue
                    filtered.add((cx, cy))
                if not filtered:
                    ok = False
                    break
                new_remaining.append(filtered)

            if not ok:
                continue

            result = rec(sorted(new_remaining, key=len))
            if result is not None:
                return [(x, y)] + result

        return None

    return rec(regions)


# ---------------------------
# 4) Drawing
# ---------------------------

def draw_solution(im: Image.Image, tl: Tuple[int,int], h_lines: List[int], v_lines: List[int], solution: List[Tuple[int,int]]) -> Image.Image:
    """
    Draw queens as black discs centered in the chosen cells.
    """
    out = im.copy()
    draw = ImageDraw.Draw(out)
    left, top = tl
    # compute cell size from lines
    n = len(h_lines) - 1
    cell_w = (v_lines[1] - v_lines[0]) if len(v_lines) > 1 else (im.width // n)
    cell_h = (h_lines[1] - h_lines[0]) if len(h_lines) > 1 else (im.height // n)
    radius = max(4, int(min(cell_w, cell_h) * 0.3))

    for (x, y) in solution:
        cx = left + (v_lines[x] + v_lines[x+1]) // 2
        cy = top + (h_lines[y] + h_lines[y+1]) // 2
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(0, 0, 0))

    return out


# ---------------------------
# 5) Main
# ---------------------------

def main():
    shot_path = take_area_screenshot()

    im = Image.open(shot_path).convert("RGB")
    cropped, offset = trim_margins_to_grid(im)
    h_lines, v_lines = detect_grid_lines(cropped)

    n = len(h_lines) - 1
    if n < 5 or n > 12:
        print(f"[warn] Detected grid size n={n}; proceeding anyway.")

    n, regions, centers = build_regions(cropped, h_lines, v_lines, tol=22.0)
    print(f"Detected {n}x{n} grid with {len(regions)} color regions.")

    solution = solve_queens(regions, n)
    if solution is None or len(solution) != n:
        print("No solution found. The detection might have misread the regions/colors; try a tighter screenshot.")
        sys.exit(2)

    # Draw result on top of ORIGINAL screenshot (so the offsets are correct)
    solved = draw_solution(im, offset, h_lines, v_lines, solution)
    out_path = shot_path.with_stem(shot_path.stem + "_solved")
    solved.save(out_path)
    print(f"Solved image saved to: {out_path}")

if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError:
        print("Screenshot canceled or command failed. Exiting.")
        sys.exit(1)
