"""
Unified Data Preparation Pipeline — Option 2 (Multilingual Neural Dialogue Generation)
Languages: Egyptian Arabic (ar-EG) + English (en)

Sources (Parquet, compatible with datasets >= 4.0 without trust_remote_code):
  - ar-EG: Kamyar-zeinalipour/arabic_multi_dialect_dialogue (ShawarmaChats, Egyptian columns)
  - en:    roskoN/dailydialog (refs/convert/parquet, full config)

Outputs (saved under --out-dir, default: data/processed):
  - train.jsonl, val.jsonl, test.jsonl   (UTF-8, ensure_ascii=False)
  - stats.json                          (exact counts & length stats for EDA/Report)
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset


# ---------------------------------------------------------------------------
# Constants & Pre-compiled Regexes
# ---------------------------------------------------------------------------
SHAWARMA_REPO = "Kamyar-zeinalipour/arabic_multi_dialect_dialogue"
EG_DIALOGUE_COLS = (
    "egy_fixed_dialogue_v2",
    "egy_fixed_dialogue_v1",
    "egy_gemini_json_no_ref",
)
DAILYDIALOG_PARQUET_URLS = {
    "train": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/refs%2Fconvert%2Fparquet/full/train/0000.parquet",
    "val": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/refs%2Fconvert%2Fparquet/full/validation/0000.parquet",
    "test": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/refs%2Fconvert%2Fparquet/full/test/0000.parquet",
}

CONTEXT_SEP = " || "
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
SPACE_BEFORE_PUNCT_EN_RE = re.compile(r"\s+([.,!?;:])")
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
AR_ALEF_RE = re.compile(r"[إأآا]")


# ---------------------------------------------------------------------------
# Text Cleaning & Parsing Helpers
# ---------------------------------------------------------------------------
def clean_text(text: Any, lang: str, normalize_ar: bool = False) -> str:
    """Light, dialogue-safe cleaning: preserves punctuation (?, ؟, !, ., ,)."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = ZERO_WIDTH_RE.sub("", s).replace("\n", " ")
    s = MULTI_SPACE_RE.sub(" ", s).strip()

    # DailyDialog often inserts spaces before punctuation (e.g., "Good afternoon .")
    if lang == "en":
        s = SPACE_BEFORE_PUNCT_EN_RE.sub(r"\1", s)
    elif lang == "ar-EG" and normalize_ar:
        # Optional & OFF by default (enable only for explicit ablation experiments)
        s = AR_ALEF_RE.sub("ا", s).replace("ى", "ي").replace("\u0640", "")

    return s.strip()


def parse_dialogue_turns(raw: Any) -> list[str]:
    """Safely extract ordered utterance strings from ShawarmaChats JSON/dict fields."""
    if raw is None:
        return []

    if isinstance(raw, str):
        raw_str = raw.strip()
        if not raw_str or raw_str.lower() == "none":
            return []
        raw_str = CODE_FENCE_RE.sub("", raw_str).strip()
        try:
            raw = json.loads(raw_str)
        except json.JSONDecodeError:
            try:
                raw = ast.literal_eval(raw_str)
            except (ValueError, SyntaxError):
                return []

    if isinstance(raw, dict):
        raw = raw.get("dialogue", [])

    if not isinstance(raw, list):
        return []

    turns: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            txt = item.get("text")
            if txt:
                turns.append(str(txt))
        elif isinstance(item, str) and item.strip():
            turns.append(item)
    return turns


def pick_egyptian_dialogue(row: dict[str, Any]) -> tuple[Any | None, str]:
    """Select the highest-quality available Egyptian dialogue column."""
    for col in EG_DIALOGUE_COLS:
        val = row.get(col)
        if val is not None:
            s = str(val).strip()
            if s and s.lower() != "none":
                return val, col
    return None, "missing"


def build_pairs_from_turns(
    conv_id: str,
    lang: str,
    raw_turns: list[str],
    max_context_turns: int,
    min_chars: int,
    normalize_ar: bool,
) -> list[dict[str, Any]]:
    """Create (context -> response) pairs using up to `max_context_turns` preceding turns."""
    cleaned = [
        t
        for t in (clean_text(x, lang, normalize_ar=normalize_ar) for x in raw_turns)
        if len(t) >= min_chars
    ]
    if len(cleaned) < 2:
        return []

    pairs: list[dict[str, Any]] = []
    for i in range(1, len(cleaned)):
        ctx_turns = cleaned[max(0, i - max_context_turns) : i]
        pairs.append(
            {
                "conv_id": conv_id,
                "lang": lang,
                "turn_idx": i,
                "context_turns": ctx_turns,
                "context": CONTEXT_SEP.join(ctx_turns),
                "last_turn": ctx_turns[-1],
                "response": cleaned[i],
            }
        )
    return pairs


# ---------------------------------------------------------------------------
# Dataset Loaders
# ---------------------------------------------------------------------------
def _extract_shawarma_rows(
    split_ds: Any, split_label: str
) -> tuple[list[tuple[str, list[str]]], dict[str, int]]:
    """Extract unique (pageID, turns) Egyptian dialogues from a ShawarmaChats split."""
    extracted: list[tuple[str, list[str]]] = []
    source_counter: Counter[str] = Counter()
    seen_pages: set[str] = set()

    for idx, row in enumerate(split_ds):
        page_id = row.get("pageID")
        gid = str(page_id) if page_id is not None else f"{split_label}_{idx}"
        if gid in seen_pages:
            continue

        raw_dia, col_used = pick_egyptian_dialogue(row)
        if raw_dia is None:
            continue

        turns = parse_dialogue_turns(raw_dia)
        if len(turns) < 2:
            continue

        seen_pages.add(gid)
        source_counter[col_used] += 1
        extracted.append((gid, turns))

    print(
        f"[ar-EG] {split_label}: {len(extracted)} unique dialogues | "
        f"sources={dict(source_counter)}"
    )
    return extracted, dict(source_counter)


def load_egyptian_shawarma(
    val_ratio: float,
    seed: int,
    max_context_turns: int,
    min_chars: int,
    normalize_ar: bool,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load ShawarmaChats, extract Egyptian dialogues, and split train -> train/val by pageID."""
    print(f"[ar-EG] Loading {SHAWARMA_REPO} ...")
    ds = load_dataset(SHAWARMA_REPO)
    print(f"[ar-EG] Available splits: {list(ds.keys())}")

    eg_train_rows, train_src = _extract_shawarma_rows(ds["train"], "train")
    eg_test_rows, test_src = _extract_shawarma_rows(ds["test"], "test")

    # Guarantee zero pageID leakage between train pool and test split
    test_gids = {gid for gid, _ in eg_test_rows}
    before_filter = len(eg_train_rows)
    eg_train_rows = [(gid, turns) for gid, turns in eg_train_rows if gid not in test_gids]
    overlap_removed = before_filter - len(eg_train_rows)
    if overlap_removed:
        print(f"[ar-EG] Removed {overlap_removed} overlapping pageIDs from train pool.")

    # Split train pool into train / val by pageID
    group_ids = sorted({gid for gid, _ in eg_train_rows})
    random.Random(seed).shuffle(group_ids)
    n_val = max(1, int(round(len(group_ids) * val_ratio)))
    val_groups = set(group_ids[:n_val])

    splits_pairs: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    dialog_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for idx, (gid, turns) in enumerate(eg_train_rows):
        target = "val" if gid in val_groups else "train"
        pairs = build_pairs_from_turns(
            conv_id=f"eg_{gid}_{idx}",
            lang="ar-EG",
            raw_turns=turns,
            max_context_turns=max_context_turns,
            min_chars=min_chars,
            normalize_ar=normalize_ar,
        )
        if pairs:
            splits_pairs[target].extend(pairs)
            dialog_counts[target] += 1

    for idx, (gid, turns) in enumerate(eg_test_rows):
        pairs = build_pairs_from_turns(
            conv_id=f"eg_test_{gid}_{idx}",
            lang="ar-EG",
            raw_turns=turns,
            max_context_turns=max_context_turns,
            min_chars=min_chars,
            normalize_ar=normalize_ar,
        )
        if pairs:
            splits_pairs["test"].extend(pairs)
            dialog_counts["test"] += 1

    meta = {
        "source": SHAWARMA_REPO,
        "dialogues_with_pairs": dialog_counts,
        "egy_column_sources": {"train_pool": train_src, "test": test_src},
        "train_test_pageid_overlap_removed": overlap_removed,
    }
    return splits_pairs, meta


def load_english_dailydialog(
    max_context_turns: int,
    min_chars: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load DailyDialog Parquet files preserving official train/val/test splits."""
    print("[en] Loading roskoN/dailydialog (refs/convert/parquet) ...")
    splits_pairs: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    dialog_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for split_name, url in DAILYDIALOG_PARQUET_URLS.items():
        split_ds = load_dataset("parquet", data_files=url, split="train")
        for idx, row in enumerate(split_ds):
            turns = row.get("utterances") or []
            row_id = row.get("id", idx)
            pairs = build_pairs_from_turns(
                conv_id=f"en_{split_name}_{row_id}",
                lang="en",
                raw_turns=list(turns),
                max_context_turns=max_context_turns,
                min_chars=min_chars,
                normalize_ar=False,
            )
            if pairs:
                splits_pairs[split_name].extend(pairs)
                dialog_counts[split_name] += 1

    meta = {
        "source": "roskoN/dailydialog (refs/convert/parquet)",
        "dialogues_with_pairs": dialog_counts,
    }
    return splits_pairs, meta


# ---------------------------------------------------------------------------
# Deduplication, Statistics & IO
# ---------------------------------------------------------------------------
def deduplicate_pairs(pairs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Remove exact duplicate (lang, context, response) triples inside a split."""
    seen: set[tuple[str, str, str]] = set()
    kept: list[dict[str, Any]] = []
    for p in pairs:
        key = (p["lang"], p["context"], p["response"])
        if key not in seen:
            seen.add(key)
            kept.append(p)
    return kept, len(pairs) - len(kept)


def compute_split_stats(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-language counts and word-length summary statistics."""
    by_lang: dict[str, list[dict[str, Any]]] = {"ar-EG": [], "en": []}
    for p in pairs:
        if p["lang"] in by_lang:
            by_lang[p["lang"]].append(p)

    stats: dict[str, Any] = {"total_pairs": len(pairs), "by_lang": {}}
    for lang, sub in by_lang.items():
        if not sub:
            stats["by_lang"][lang] = {"pairs": 0}
            continue
        ctx_sum = resp_sum = ctx_max = resp_max = 0
        for p in sub:
            cl = len(p["context"].split())
            rl = len(p["response"].split())
            ctx_sum += cl
            resp_sum += rl
            if cl > ctx_max:
                ctx_max = cl
            if rl > resp_max:
                resp_max = rl
        n = len(sub)
        stats["by_lang"][lang] = {
            "pairs": n,
            "avg_context_words": round(ctx_sum / n, 2),
            "max_context_words": ctx_max,
            "avg_response_words": round(resp_sum / n, 2),
            "max_response_words": resp_max,
        }
    return stats


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write list of dicts as UTF-8 JSONL with Arabic characters preserved."""
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare unified ar-EG + en dialogue dataset (Option 2)."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--max-context-turns", type=int, default=2)
    parser.add_argument("--min-chars", type=int, default=2)
    parser.add_argument(
        "--normalize-ar",
        action="store_true",
        help="Optional Arabic alef/ya/tatweel normalization (OFF by default).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    eg_splits, eg_meta = load_egyptian_shawarma(
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_context_turns=args.max_context_turns,
        min_chars=args.min_chars,
        normalize_ar=args.normalize_ar,
    )
    en_splits, en_meta = load_english_dailydialog(
        max_context_turns=args.max_context_turns,
        min_chars=args.min_chars,
    )

    stats: dict[str, Any] = {
        "config": {
            "seed": args.seed,
            "val_ratio_for_ar_eg": args.val_ratio,
            "max_context_turns": args.max_context_turns,
            "min_chars": args.min_chars,
            "normalize_ar": args.normalize_ar,
            "context_sep": CONTEXT_SEP,
        },
        "sources": {"ar-EG": eg_meta, "en": en_meta},
        "splits": {},
        "duplicates_removed": {},
    }

    for split_name in ("train", "val", "test"):
        deduped, removed = deduplicate_pairs(eg_splits[split_name] + en_splits[split_name])
        rng.shuffle(deduped)

        out_path = args.out_dir / f"{split_name}.jsonl"
        save_jsonl(out_path, deduped)

        stats["duplicates_removed"][split_name] = removed
        stats["splits"][split_name] = compute_split_stats(deduped)
        print(f"[DONE] {out_path} -> {len(deduped)} pairs (removed {removed} duplicates)")

    stats_path = args.out_dir / "stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"[DONE] Summary saved to {stats_path}")


if __name__ == "__main__":
    main()