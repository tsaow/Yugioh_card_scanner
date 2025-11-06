import os
from typing import List, Tuple

import cv2
import numpy as np


def ensure_directory_exists(directory_path: str) -> None:
    if not os.path.exists(directory_path):
        os.makedirs(directory_path, exist_ok=True)


def order_points_clockwise(points: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = points.sum(axis=1)
    rect[0] = points[np.argmin(s)]
    rect[2] = points[np.argmax(s)]
    diff = np.diff(points, axis=1)
    rect[1] = points[np.argmin(diff)]
    rect[3] = points[np.argmax(diff)]
    return rect


def try_deskew_perspective(image_bgr: np.ndarray) -> np.ndarray:
    image = image_bgr.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(gray, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edged = cv2.dilate(edged, kernel, iterations=1)

    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image_bgr

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    page_quad = None
    for contour in contours[:10]:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4:
            page_quad = approx.reshape(4, 2)
            break

    if page_quad is None:
        return image_bgr

    rect = order_points_clockwise(page_quad.astype("float32"))
    (tl, tr, br, bl) = rect

    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    max_width = int(max(width_top, width_bottom))

    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    max_height = int(max(height_left, height_right))

    if max_width < 100 or max_height < 100:
        return image_bgr

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype="float32",
    )

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image_bgr, M, (max_width, max_height), flags=cv2.INTER_CUBIC)
    return warped


def compute_cell_bounds(
    image_shape: Tuple[int, int, int],
    rows: int,
    cols: int,
    margin_px: int,
    overlap_pct: float,
) -> List[Tuple[int, int, int, int]]:
    height, width = image_shape[:2]
    x0 = margin_px
    y0 = margin_px
    x1 = width - margin_px
    y1 = height - margin_px

    cropped_width = max(0, x1 - x0)
    cropped_height = max(0, y1 - y0)

    cell_width = cropped_width // cols
    cell_height = cropped_height // rows

    dx = int(cell_width * max(0.0, overlap_pct))
    dy = int(cell_height * max(0.0, overlap_pct))

    bounds = []
    for r in range(rows):
        for c in range(cols):
            base_x_start = x0 + c * cell_width
            base_y_start = y0 + r * cell_height
            base_x_end = base_x_start + cell_width
            base_y_end = base_y_start + cell_height

            x_start = max(0, base_x_start - dx)
            y_start = max(0, base_y_start - dy)
            x_end = min(width, base_x_end + dx)
            y_end = min(height, base_y_end + dy)

            bounds.append((x_start, y_start, x_end, y_end))
    return bounds


def apply_inner_crop(bounds: Tuple[int, int, int, int], inner_crop_pct: float) -> Tuple[int, int, int, int]:
    if inner_crop_pct <= 0:
        return bounds
    x0, y0, x1, y1 = bounds
    w = x1 - x0
    h = y1 - y0
    dx = int(w * inner_crop_pct)
    dy = int(h * inner_crop_pct)
    return (x0 + dx, y0 + dy, x1 - dx, y1 - dy)


def split_binder_page(
    image_path: str,
    output_dir: str,
    rows: int = 3,
    cols: int = 3,
    margin_px: int = 12,
    inner_crop_pct: float = 0.03,
    overlap_pct: float = 0.15,
    deskew: bool = False,
) -> List[str]:
    ensure_directory_exists(output_dir)

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        return []

    if deskew:
        image_bgr = try_deskew_perspective(image_bgr)

    cell_bounds = compute_cell_bounds(image_bgr.shape, rows, cols, margin_px, overlap_pct)
    saved_paths: List[str] = []

    base = os.path.splitext(os.path.basename(image_path))[0]

    index = 0
    for r in range(rows):
        for c in range(cols):
            bounds = cell_bounds[index]
            index += 1
            bounds = apply_inner_crop(bounds, inner_crop_pct)
            x0, y0, x1, y1 = bounds
            roi = image_bgr[y0:y1, x0:x1]
            if roi.size == 0:
                continue
            out_name = f"{base}_r{r+1}c{c+1}.jpg"
            out_path = os.path.join(output_dir, out_name)
            cv2.imwrite(out_path, roi, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            saved_paths.append(out_path)

    return saved_paths


def split_directory(
    input_dir: str,
    output_dir: str,
    rows: int = 3,
    cols: int = 3,
    margin_px: int = 12,
    inner_crop_pct: float = 0.03,
    overlap_pct: float = 0.15,
    deskew: bool = False,
) -> List[str]:
    ensure_directory_exists(output_dir)

    supported_ext = {".jpg", ".jpeg", ".png"}
    saved: List[str] = []
    for name in sorted(os.listdir(input_dir)):
        ext = os.path.splitext(name)[1].lower()
        if ext not in supported_ext:
            continue
        page_path = os.path.join(input_dir, name)
        saved.extend(
            split_binder_page(
                page_path,
                output_dir,
                rows=rows,
                cols=cols,
                margin_px=margin_px,
                inner_crop_pct=inner_crop_pct,
                overlap_pct=overlap_pct,
                deskew=deskew,
            )
        )
    return saved
