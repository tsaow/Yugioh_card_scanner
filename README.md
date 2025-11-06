## Yu-Gi-Oh Binder Scanner

Split 3×3 binder page photos into individual card crops, OCR the card name and set code, then fetch price estimates from YGOPRODeck.

### 1) Prerequisites
- Python 3.10+
- OpenAI key if using LLM OCR
- macOS optional (for HEIC → JPEG via `sips`). Tesseract is only needed if you choose Tesseract OCR.

```bash
# Optional (Tesseract mode only)
brew install tesseract
```

### 2) Install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3) Set your environment
Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-...your-key...
# Optional:
OCR_MODEL=gpt-4o-mini
```

### 4) Put your photos in place
- Raw binder photos (.heic or .jpg): `photos/`
- Converted pages (JPEG): `photos_converted/jpeg/`
- Card crops (3×3 splits): `photos_converted/cards/`
- Reports: `output/`

### 5) Convert HEIC → JPEG (if needed)
```bash
python hiec_converter.py --src photos --dest photos_converted/jpeg
```

### 6) Run the scan
- LLM OCR (recommended):

```bash
python scan_cards.py \
  --cards-dir photos_converted/cards \
  --output-dir output \
  --ocr-engine llm \
  --workers 6
```

- Full pipeline (split 3×3 pages + scan):

```bash
python scan_cards.py \
  --do-split \
  --input-dir photos_converted/jpeg \
  --cards-dir photos_converted/cards \
  --output-dir output \
  --ocr-engine llm \
  --rows 3 --cols 3 \
  --margin 12 \
  --inner-crop 0.03 \
  --overlap 0.15 \
  --workers 6
```

- Tesseract OCR (no OpenAI key required):

```bash
python scan_cards.py \
  --cards-dir photos_converted/cards \
  --output-dir output \
  --ocr-engine tesseract \
  --workers 4
```

### 7) What you get
- `output/cards_report.csv`: compact table of results
- `output/cards_details.json`: full details per card (incl. OCR text and raw API)
- `output/debug.log`: only when `--debug` is used

### 8) Useful flags (keep it simple)
- `--ocr-engine`: `llm` (default) or `tesseract`
- `--ocr-model`: override model (else uses `OCR_MODEL` or `gpt-4o-mini`)
- `--workers`: parallel processes for OCR + pricing
- Split tuning when using `--do-split`:
  - `--rows/--cols` (default 3/3)
  - `--margin` outer page margin in pixels (default 12)
  - `--inner-crop` shave inside each cell (default 0.03)
  - `--overlap` expand each cell (default 0.15)
  - `--deskew true|false` try perspective fix (default false)

### 9) Optional: OpenAI Batch OCR
- Create a batch file for many cards (runs on OpenAI’s batch endpoint):

```bash
python batch_ocr.py create --cards-dir photos_converted/cards --model gpt-4o-mini
```

- Poll for results and write parsed outputs (optionally price them):

```bash
python batch_ocr.py poll --batch-id <from-create-step> --output-dir output --price
```

Tip: the create step writes `output/batch_meta.json` with the `batch_id`.

### 10) Troubleshooting
- Missing key: set `OPENAI_API_KEY` (or `OPENAI_KEY`) in `.env`.
- No crops produced: check your source pages in `photos_converted/jpeg/` and split params (`--margin/--inner-crop/--overlap`).
- Tesseract not found: `brew install tesseract` (macOS) and re-run with `--ocr-engine tesseract`.
- Slow runs: lower `--workers` on low-memory machines.
