import argparse
import csv
import json
import os
import time
import traceback
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from binder_splitter import split_directory
from card_ocr import ocr_card
from price_lookup import lookup_card

import concurrent.futures
from llm_ocr import llm_ocr_card
from dotenv import load_dotenv


@dataclass
class CardRecord:
    page_image: Optional[str]
    crop_file: str
    ocr_name: Optional[str]
    ocr_set_code: Optional[str]
    matched_name: Optional[str]
    set_name: Optional[str]
    set_code: Optional[str]
    rarity: Optional[str]
    price_tcgplayer: Optional[float]
    price_cardmarket: Optional[float]
    price_ebay: Optional[float]
    quantity: int
    subtotal: Optional[float]


def ensure_directory_exists(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def infer_page_from_crop(crop_path: str) -> Optional[str]:
    base = os.path.basename(crop_path)
    if "_r" in base and "c" in base:
        try:
            page = base.split("_r")[0] + ".jpg"
            return page
        except Exception:
            return None
    return None


def process_single_card(args: Tuple[str, str, Optional[str]]) -> Dict:
    path, ocr_engine, llm_model = args
    if ocr_engine == "llm":
        ocr = llm_ocr_card(path, model=llm_model)
        if not ocr.get("name_guess") and not ocr.get("set_code"):
            raise RuntimeError(f"LLM OCR returned no result for {os.path.basename(path)}: {ocr.get('ocr_text')}")
    else:
        ocr = ocr_card(path)

    result = lookup_card(ocr.get("name_guess"), ocr.get("set_code"))
    prices = result.get("prices", {})
    price = prices.get("tcgplayer") or prices.get("cardmarket") or prices.get("ebay")
    subtotal = None if price is None else round(price, 2)

    rec = CardRecord(
        page_image=infer_page_from_crop(path),
        crop_file=os.path.basename(path),
        ocr_name=ocr.get("name_guess"),
        ocr_set_code=ocr.get("set_code"),
        matched_name=result.get("matched_name"),
        set_name=result.get("set"),
        set_code=result.get("set_code"),
        rarity=result.get("rarity"),
        price_tcgplayer=prices.get("tcgplayer"),
        price_cardmarket=prices.get("cardmarket"),
        price_ebay=prices.get("ebay"),
        quantity=1,
        subtotal=subtotal,
    )
    record_dict = asdict(rec)
    record_dict["raw_api"] = result.get("raw")
    record_dict["ocr_text"] = ocr.get("ocr_text")
    return record_dict


def process_cards(cards_dir: str, workers: int, ocr_engine: str, llm_model: Optional[str], debug: bool, sample: Optional[int], seed: Optional[int]) -> Tuple[List[Dict], List[Dict]]:
    supported_ext = {".jpg", ".jpeg", ".png"}
    card_paths: List[str] = []
    for name in sorted(os.listdir(cards_dir)):
        ext = os.path.splitext(name)[1].lower()
        if ext in supported_ext:
            card_paths.append(os.path.join(cards_dir, name))

    if not card_paths:
        return [], []

    total = len(card_paths)
    if sample is not None and sample > 0 and sample < total:
        if seed is not None:
            random.seed(seed)
        card_paths = random.sample(card_paths, sample)

    if debug:
        api_key_present = bool(os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_KEY"))
        print(f"[DEBUG] Enqueuing {len(card_paths)} cards (of {total}) | workers={workers} | engine={ocr_engine} | model={llm_model} | api_key_present={api_key_present}")

    records: List[Dict] = []
    errors: List[Dict] = []
    start_time = time.time()
    max_workers = max(1, int(workers))
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_single_card, (path, ocr_engine, llm_model)): path
            for path in card_paths
        }
        for fut in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Scanning cards"):
            try:
                records.append(fut.result())
            except Exception as e:
                path = futures.get(fut, "?")
                if debug:
                    tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
                    errors.append({"file": os.path.basename(path), "error": str(e), "trace": tb})
                continue
    elapsed = time.time() - start_time

    if debug:
        print(f"[DEBUG] Finished scan in {elapsed:.2f}s | successes={len(records)} | failures={len(errors)}")

    return records, errors


def write_reports(records: List[Dict], output_dir: str) -> None:
    ensure_directory_exists(output_dir)

    csv_path = os.path.join(output_dir, "cards_report.csv")
    json_path = os.path.join(output_dir, "cards_details.json")

    fieldnames = [
        "page_image",
        "crop_file",
        "ocr_name",
        "ocr_set_code",
        "matched_name",
        "set_name",
        "set_code",
        "rarity",
        "price_tcgplayer",
        "price_cardmarket",
        "price_ebay",
        "quantity",
        "subtotal",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow({key: rec.get(key) for key in fieldnames})

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def write_debug(errors: List[Dict], output_dir: str, meta: Dict[str, str]) -> None:
    if not errors and not meta:
        return
    ensure_directory_exists(output_dir)
    dbg_path = os.path.join(output_dir, "debug.log")
    with open(dbg_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta, "errors": errors}, ensure_ascii=False, indent=2))


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Split binder pages, OCR, and price Yu-Gi-Oh cards.")
    parser.add_argument("--input-dir", default="photos_converted/jpeg", help="Directory of binder page photos")
    parser.add_argument("--cards-dir", default="photos_converted/cards", help="Directory to write/read individual card crops")
    parser.add_argument("--output-dir", default="output", help="Directory for CSV/JSON reports")

    parser.add_argument("--do-split", action="store_true", help="Perform 3x3 splitting before scanning")
    parser.add_argument("--deskew", default="false", choices=["true", "false"], help="Attempt perspective deskew on pages")
    parser.add_argument("--rows", type=int, default=3, help="Grid rows")
    parser.add_argument("--cols", type=int, default=3, help="Grid cols")
    parser.add_argument("--margin", type=int, default=12, help="Outer margin in pixels before slicing")
    parser.add_argument("--inner-crop", type=float, default=0.03, help="Inner crop percent inside each cell (0.0-0.2)")
    parser.add_argument("--overlap", type=float, default=0.15, help="Overlap percent to expand each cell outward (e.g., 0.15)")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers for OCR+pricing")
    parser.add_argument("--ocr-engine", choices=["llm", "tesseract"], default="llm", help="Choose OCR engine")
    parser.add_argument("--ocr-model", default=None, help="Override LLM OCR model (default uses OCR_MODEL env or 'gpt-4o-mini')")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging and write output/debug.log")
    parser.add_argument("--sample", type=int, default=None, help="Process a random subset of N images (for quick tests)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for --sample")

    args = parser.parse_args()

    deskew_flag = True if str(args.deskew).lower() == "true" else False

    if args.debug:
        masked = "set" if (os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_KEY")) else "missing"
        print(f"[DEBUG] Config: engine={args.ocr_engine} model={args.ocr_model} workers={args.workers} api_key={masked} sample={args.sample} seed={args.seed}")
        print(f"[DEBUG] Paths: cards_dir={args.cards_dir} output_dir={args.output_dir}")

    if args.do_split:
        ensure_directory_exists(args.cards_dir)
        print("Splitting binder pages into individual cards...")
        split_directory(
            input_dir=args.input_dir,
            output_dir=args.cards_dir,
            rows=args.rows,
            cols=args.cols,
            margin_px=args.margin,
            inner_crop_pct=args.inner_crop,
            overlap_pct=args.overlap,
            deskew=deskew_flag,
        )

    print(f"Running {args.ocr_engine.upper()} OCR and price lookup in parallel...")
    records, errors = process_cards(
        args.cards_dir,
        workers=args.workers,
        ocr_engine=args.ocr_engine,
        llm_model=args.ocr_model,
        debug=args.debug,
        sample=args.sample,
        seed=args.seed,
    )

    # If sampling, just print the OCR responses and exit early
    if args.sample is not None:
        if records:
            for rec in records:
                print("=== SAMPLE ===")
                print(f"file: {rec.get('crop_file')}")
                print(f"name_guess: {rec.get('ocr_name')}")
                print(f"set_code: {rec.get('ocr_set_code')}")
                print("ocr_text:")
                print(rec.get("ocr_text"))
                print()
        if errors:
            for err in errors:
                print("=== SAMPLE ERROR ===")
                print(f"file: {err.get('file')}")
                print(f"error: {err.get('error')}")
                if args.debug:
                    print("trace:")
                    print(err.get("trace"))
                print()
        return

    if args.debug:
        meta = {
            "engine": args.ocr_engine,
            "model": args.ocr_model or "(env/default)",
            "workers": str(args.workers),
            "num_records": str(len(records)),
            "num_errors": str(len(errors)),
            "sample": str(args.sample) if args.sample is not None else "all",
        }
        write_debug(errors, args.output_dir, meta)

    write_reports(records, args.output_dir)
    print(f"Done. Wrote CSV and JSON to '{args.output_dir}'.")


if __name__ == "__main__":
    main()
