import re
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import pytesseract


SET_CODE_REGEX = re.compile(r"[A-Z0-9]{2,6}-[A-Z0-9]{2,6}")


def load_bgr(image_path: str) -> np.ndarray:
    return cv2.imread(image_path)


def to_pil_rgb(image_bgr: np.ndarray) -> Image.Image:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(image_rgb)


def enhance_for_ocr(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.medianBlur(gray, 3)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def crop_bottom_band(image_bgr: np.ndarray, fraction: float = 0.35) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    y0 = int(h * (1.0 - fraction))
    return image_bgr[y0:h, 0:w]


def crop_top_band(image_bgr: np.ndarray, fraction: float = 0.35) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    y1 = int(h * fraction)
    return image_bgr[0:y1, 0:w]


def run_tesseract(image_bgr: np.ndarray, psm: int = 6) -> str:
    pil = to_pil_rgb(image_bgr)
    config = f"--oem 3 --psm {psm}"
    text = pytesseract.image_to_string(pil, config=config)
    return text


def extract_set_code(text: str) -> Optional[str]:
    for ln in (ln.strip() for ln in text.splitlines() if ln.strip()):
        m = SET_CODE_REGEX.search(ln.replace(" ", "").upper())
        if m:
            return m.group(0)
    return None


def extract_name(text: str) -> Optional[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None

    candidates = []
    for ln in lines:
        if SET_CODE_REGEX.search(ln.upper()):
            continue
        if sum(ch.isdigit() for ch in ln) > max(1, len(ln) // 5):
            continue
        candidates.append(ln)

    if not candidates:
        candidates = lines

    def score_name(s: str) -> Tuple[int, int, int]:
        upper_ratio = sum(1 for c in s if c.isalpha() and c.isupper())
        return (upper_ratio, len(s), -sum(1 for c in s if c.isdigit()))

    best = max(candidates, key=score_name)
    return best if best else None


def ocr_card(image_path: str) -> Dict[str, Optional[str]]:
    bgr = load_bgr(image_path)
    if bgr is None:
        return {"ocr_text": None, "name_guess": None, "set_code": None}

    # Name strictly from top half
    top_region = crop_top_band(bgr, fraction=0.5)
    top_enhanced = enhance_for_ocr(top_region)
    top_text_1 = run_tesseract(top_enhanced, psm=6)
    top_scaled = cv2.resize(top_enhanced, None, fx=1.3, fy=1.3, interpolation=cv2.INTER_CUBIC)
    top_text_2 = run_tesseract(top_scaled, psm=7)
    top_text = f"{top_text_1}\n{top_text_2}".strip()

    # Set code and details strictly from bottom half
    bottom_region = crop_bottom_band(bgr, fraction=0.5)
    bottom_enhanced = enhance_for_ocr(bottom_region)
    bottom_text_1 = run_tesseract(bottom_enhanced, psm=6)
    bottom_scaled = cv2.resize(bottom_enhanced, None, fx=1.3, fy=1.3, interpolation=cv2.INTER_CUBIC)
    bottom_text_2 = run_tesseract(bottom_scaled, psm=6)
    bottom_text = f"{bottom_text_1}\n{bottom_text_2}".strip()

    name_guess = extract_name(top_text)
    set_code = extract_set_code(bottom_text)

    combined = f"TOP OCR (top half):\n{top_text}\n\nBOTTOM OCR (bottom half):\n{bottom_text}"

    return {
        "ocr_text": combined,
        "name_guess": name_guess,
        "set_code": set_code,
    }
