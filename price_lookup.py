from typing import Any, Dict, List, Optional, Tuple

import requests
from rapidfuzz import fuzz


YGOPRODECK_URL = "https://db.ygoprodeck.com/api/v7/cardinfo.php"


def fetch_cards_by_fname(query: str) -> List[Dict[str, Any]]:
    try:
        resp = requests.get(YGOPRODECK_URL, params={"fname": query, "misc": "yes"}, timeout=15)
        if resp.status_code != 200:
            return []
        payload = resp.json()
        return payload.get("data", [])
    except Exception:
        return []


def choose_best_card(candidates: List[Dict[str, Any]], ocr_name: Optional[str]) -> Optional[Dict[str, Any]]:
    if not candidates:
        return None
    if not ocr_name:
        return candidates[0]

    def score(card: Dict[str, Any]) -> int:
        return fuzz.partial_ratio(ocr_name, card.get("name", ""))

    best = max(candidates, key=score)
    return best


def choose_best_set_entry(card: Dict[str, Any], set_code_hint: Optional[str]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    sets = card.get("card_sets", []) or []
    if not sets:
        return None, None

    if set_code_hint:
        uppercase_hint = set_code_hint.upper()
        for entry in sets:
            if entry.get("set_code", "").upper() == uppercase_hint:
                return entry, uppercase_hint

    return sets[0], sets[0].get("set_code")


def extract_price_fields(card: Dict[str, Any]) -> Dict[str, Optional[float]]:
    prices = card.get("card_prices", []) or []
    if not prices:
        return {"tcgplayer": None, "cardmarket": None, "ebay": None}

    p = prices[0]

    def to_float(val: Optional[str]) -> Optional[float]:
        try:
            return float(val) if val not in (None, "") else None
        except Exception:
            return None

    return {
        "tcgplayer": to_float(p.get("tcgplayer_price")),
        "cardmarket": to_float(p.get("cardmarket_price")),
        "ebay": to_float(p.get("ebay_price")),
    }


def lookup_card(ocr_name: Optional[str], set_code_hint: Optional[str]) -> Dict[str, Any]:
    queries: List[str] = []
    if ocr_name:
        queries.append(ocr_name)
    if set_code_hint:
        queries.append(set_code_hint)

    best_card: Optional[Dict[str, Any]] = None
    for q in queries:
        results = fetch_cards_by_fname(q)
        best = choose_best_card(results, ocr_name)
        if best:
            best_card = best
            break

    if not best_card and ocr_name:
        results = fetch_cards_by_fname(ocr_name)
        best_card = choose_best_card(results, ocr_name)

    if not best_card:
        return {
            "found": False,
            "matched_name": None,
            "set": None,
            "set_code": None,
            "rarity": None,
            "prices": {"tcgplayer": None, "cardmarket": None, "ebay": None},
            "raw": None,
        }

    set_entry, set_code = choose_best_set_entry(best_card, set_code_hint)
    prices = extract_price_fields(best_card)

    return {
        "found": True,
        "matched_name": best_card.get("name"),
        "set": None if set_entry is None else set_entry.get("set_name"),
        "set_code": set_code,
        "rarity": None if set_entry is None else set_entry.get("set_rarity"),
        "prices": prices,
        "raw": best_card,
    }

