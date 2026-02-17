import argparse
import base64
import json
import os
import time
from typing import Dict, List, Optional

import cv2
from dotenv import load_dotenv
from openai import OpenAI

from price_lookup import lookup_card


def ensure_directory_exists(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def b64_from_image(path: str) -> str:
    image_bgr = cv2.imread(path)
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def top_bottom_b64(path: str) -> (str, str):
    image_bgr = cv2.imread(path)
    if image_bgr is None:
        raise RuntimeError(f"Failed to read: {path}")
    h, w = image_bgr.shape[:2]
    top = image_bgr[0 : h // 2, 0:w]
    bot = image_bgr[h // 2 : h, 0:w]
    ok1, buf1 = cv2.imencode(".jpg", top, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    ok2, buf2 = cv2.imencode(".jpg", bot, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok1 or not ok2:
        raise RuntimeError(f"Failed to encode halves: {path}")
    return base64.b64encode(buf1.tobytes()).decode("utf-8"), base64.b64encode(buf2.tobytes()).decode("utf-8")


def build_requests_jsonl(cards_dir: str, model: str, out_path: str) -> int:
    supported_ext = {".jpg", ".jpeg", ".png"}
    names = [n for n in sorted(os.listdir(cards_dir)) if os.path.splitext(n)[1].lower() in supported_ext]

    ensure_directory_exists(os.path.dirname(out_path))
    count = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for name in names:
            path = os.path.join(cards_dir, name)
            top_b64, bot_b64 = top_bottom_b64(path)
            prompt = (
                "You are an OCR expert for Yu-Gi-Oh cards.\n"
                "Image A is the TOP HALF of the card and contains the card title.\n"
                "Image B is the BOTTOM HALF and may contain the set code like 'LOB-005'.\n"
                "Extract strictly: name (from Image A), set_code (from Image B if present).\n"
                "Return ONLY a compact JSON object with keys: name, set_code. No extra text."
            )
            body = {
                "model": model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": "Only return valid JSON."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "text", "text": "Image A:"},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{top_b64}"}},
                            {"type": "text", "text": "Image B:"},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{bot_b64}"}},
                        ],
                    },
                ],
            }
            line = {
                "custom_id": name,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            count += 1
    return count


def create_batch(cards_dir: str, model: Optional[str]) -> None:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_KEY")
    if not api_key:
        raise SystemExit("Missing OPENAI_API_KEY/OPENAI_KEY in environment.")

    client = OpenAI(api_key=api_key)
    chosen = model or os.getenv("OCR_MODEL") or "gpt-4o-mini"

    ensure_directory_exists("output")
    req_path = os.path.join("output", "ocr_requests.jsonl")

    n = build_requests_jsonl(cards_dir, chosen, req_path)
    print(f"Built {n} requests → {req_path}")

    input_file = client.files.create(file=open(req_path, "rb"), purpose="batch")
    batch = client.batches.create(
        input_file_id=input_file.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    meta = {"batch_id": batch.id, "input_file_id": input_file.id, "model": chosen}
    with open(os.path.join("output", "batch_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Batch created: {batch.id}. Poll with: python batch_ocr.py poll --batch-id {batch.id}")


def poll_batch(batch_id: str, output_dir: str, price: bool) -> None:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_KEY")
    if not api_key:
        raise SystemExit("Missing OPENAI_API_KEY/OPENAI_KEY in environment.")

    client = OpenAI(api_key=api_key)

    while True:
        b = client.batches.retrieve(batch_id)
        print(f"status={b.status}")
        if b.status in ("completed", "failed", "expired", "cancelled"):
            break
        time.sleep(5)

    if b.status != "completed":
        raise SystemExit(f"Batch not completed: {b.status}")

    out_id = b.output_file_id
    if not out_id:
        raise SystemExit("No output_file_id on completed batch.")

    # Download result JSONL
    ensure_directory_exists(output_dir)
    out_jsonl = os.path.join(output_dir, "batch_output.jsonl")
    content = client.files.content(out_id)
    # content is a stream-like; write to file
    with open(out_jsonl, "wb") as f:
        for chunk in content.iter_bytes():
            f.write(chunk)

    print(f"Saved batch output to {out_jsonl}")

    # Parse each line, map to filename via custom_id, and optionally price + write reports
    records: List[Dict] = []
    with open(out_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            custom_id = obj.get("custom_id")
            body = obj.get("response", {}).get("choices", [{}])[0].get("message", {}).get("content")
            name_guess = None
            set_code = None
            try:
                data = json.loads(body)
                name_guess = data.get("name")
                set_code = data.get("set_code")
            except Exception:
                pass

            result = {"crop_file": custom_id, "ocr_name": name_guess, "ocr_set_code": set_code}
            if price and (name_guess or set_code):
                look = lookup_card(name_guess, set_code)
                prices = look.get("prices", {})
                price_val = prices.get("tcgplayer") or prices.get("cardmarket") or prices.get("ebay")
                result.update(
                    {
                        "matched_name": look.get("matched_name"),
                        "set_name": look.get("set"),
                        "set_code": look.get("set_code"),
                        "rarity": look.get("rarity"),
                        "price_tcgplayer": prices.get("tcgplayer"),
                        "price_cardmarket": prices.get("cardmarket"),
                        "price_ebay": prices.get("ebay"),
                        "quantity": 1,
                        "subtotal": None if price_val is None else round(price_val, 2),
                    }
                )
            records.append(result)

    # Write a simple JSON of OCR+pricing
    out_json = os.path.join(output_dir, "batch_cards_details.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"Saved parsed details to {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI Batch OCR for Yu-Gi-Oh cards")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_create = sub.add_parser("create", help="Create a batch from cards directory")
    p_create.add_argument("--cards-dir", default="photos_converted/cards")
    p_create.add_argument("--model", default=None, help="LLM model for OCR (default OCR_MODEL or gpt-4o-mini)")

    p_poll = sub.add_parser("poll", help="Poll a batch and download results")
    p_poll.add_argument("--batch-id", required=True)
    p_poll.add_argument("--output-dir", default="output")
    p_poll.add_argument("--price", action="store_true", help="Perform pricing lookup for parsed results")

    args = parser.parse_args()

    if args.cmd == "create":
        create_batch(args.cards_dir, args.model)
    elif args.cmd == "poll":
        poll_batch(args.batch_id, args.output_dir, args.price)


if __name__ == "__main__":
    main()

