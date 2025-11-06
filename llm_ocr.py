import base64
import json
import os
import re
from typing import Dict, Optional

import cv2
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


def _read_image_b64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _crop_top_half(image_bgr):
    h, w = image_bgr.shape[:2]
    return image_bgr[0 : h // 2, 0:w]


def _crop_bottom_half(image_bgr):
    h, w = image_bgr.shape[:2]
    return image_bgr[h // 2 : h, 0:w]


def _to_temp_jpeg_bytes(image_bgr) -> bytes:
    success, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not success:
        return b""
    return buf.tobytes()


def _b64_of_bgr(image_bgr) -> str:
    data = _to_temp_jpeg_bytes(image_bgr)
    return base64.b64encode(data).decode("utf-8")


def _parse_json_loose(text: str) -> Optional[Dict[str, str]]:
    try:
        return json.loads(text)
    except Exception:
        pass
    # Strip code fences ```json ... ``` or ``` ... ```
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fenced:
        inner = fenced.group(1)
        try:
            return json.loads(inner)
        except Exception:
            pass
    # Extract first JSON object heuristically
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        candidate = text[brace_start : brace_end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            pass
    return None


def llm_ocr_card(image_path: str, model: Optional[str] = None) -> Dict[str, Optional[str]]:
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_KEY")
    if not api_key:
        return {
            "ocr_text": "LLM OCR skipped: missing OPENAI_API_KEY/OPENAI_KEY",
            "name_guess": None,
            "set_code": None,
        }

    client = OpenAI(api_key=api_key)

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        return {"ocr_text": "Image load failed", "name_guess": None, "set_code": None}

    top_bgr = _crop_top_half(image_bgr)
    bottom_bgr = _crop_bottom_half(image_bgr)

    top_b64 = _b64_of_bgr(top_bgr)
    bottom_b64 = _b64_of_bgr(bottom_bgr)

    chosen_model = model or os.getenv("OCR_MODEL") or "gpt-4o-mini"
    fallback_model = os.getenv("OCR_MODEL_FALLBACK") or "gpt-4o"

    prompt = (
        "You are an OCR expert for Yu-Gi-Oh cards.\n"
        "Image A is the TOP HALF of the card and contains the card title.\n"
        "Image B is the BOTTOM HALF and may contain the set code like 'LOB-005'.\n"
        "Extract strictly: name (from Image A), set_code (from Image B if present).\n"
        "Return ONLY a compact JSON object with keys: name, set_code. No markdown, no code fences."
    )

    def _do_call(using_model: str):
        return client.chat.completions.create(
            model=using_model,
            temperature=0,
            messages=[
                {"role": "system", "content": "Only return valid JSON without code fences."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "text", "text": "Image A:"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{top_b64}"},
                        },
                        {"type": "text", "text": "Image B:"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{bottom_b64}"},
                        },
                    ],
                },
            ],
        )

    response_text = None
    try:
        resp = _do_call(chosen_model)
        response_text = resp.choices[0].message.content
    except Exception as e:
        try:
            resp = _do_call(fallback_model)
            response_text = resp.choices[0].message.content
        except Exception as e2:
            return {
                "ocr_text": f"LLM OCR error: {str(e2)} (after fallback from {str(e)})",
                "name_guess": None,
                "set_code": None,
            }

    parsed = _parse_json_loose(response_text or "")
    if not parsed:
        return {
            "ocr_text": f"LLM returned non-JSON: {response_text}",
            "name_guess": None,
            "set_code": None,
        }

    name = parsed.get("name")
    set_code = parsed.get("set_code")

    return {
        "ocr_text": response_text,
        "name_guess": name,
        "set_code": set_code,
    }
