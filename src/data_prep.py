"""
Unified Data Preparation Pipeline — Option 2 (Multilingual Neural Dialogue Generation)
Languages: Egyptian Arabic (ar-EG) + English (en)

Sources (Parquet, compatible with datasets >= 4.0 without trust_remote_code):
  - ar-EG: Kamyar-zeinalipour/arabic_multi_dialect_dialogue (ShawarmaChats, Egyptian subset)
  - en:    roskoN/dailydialog (refs/convert/parquet, full config)

Outputs (saved under --out-dir, default: data/processed):
  - train.jsonl, val.jsonl, test.jsonl   (UTF-8, ensure_ascii=False)
  - stats.json                          (exact counts & length stats for EDA/Report)
"""

import argparse
import ast
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, List, Tuple

from datasets import load_dataset


SHAWARMA_REPO = "Kamyar-zeinalipour/arabic_multi_dialect_dialogue"
DAILYDIALOG_PARQUET_URLS = {
    "train": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/refs%2Fconvert%2Fparquet/full/train/0000.parquet",
    "val": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/refs%2Fconvert%2Fparquet/full/validation/0000.parquet",
    "test": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/refs%2Fconvert%2Fparquet/full/test/0000.parquet",
}

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
SPACE_BEFORE_PUNCT_EN_RE = re.compile(r"\s+([.,!?;:])")
CONTEXT_SEP = " || "


def clean_text(text: Any, lang: str, normalize_ar: bool = False) -> str:
    """Light, dialogue-safe cleaning: keeps punctuation (?, ؟, !, ., ,) intact."""
    if text is None:
        return ""
    s = str(text)
    s = unicodedata.normalize("NFC", s)
    s = ZERO_WIDTH_RE.sub("", s)
    s = s.replace("\n", " ")
    s = MULTI_SPACE_RE.sub(" ", s).strip()

    # DailyDialog often inserts spaces before punctuation (e.g., "Good afternoon .")
    if lang == "en":
        s = SPACE_BEFORE_PUNCT_EN_RE.sub(r"\1", s)

    # Optional & OFF by default (enable only for an explicit ablation experiment)
    if lang == "ar-EG" and normalize_ar:
        s = re.sub(r"[إأآا]", "ا", s)
        s = s.replace("ى", "ي").replace("\u0640", "")  # tatweel

    return s.strip()


def parse_dialogue_turns(raw: Any) -> List[str]:
    """Safely extract ordered utterance strings from ShawarmaChats `dialogue` field."""
    if raw is None:
        return []
    if isinstance(raw, str):
        raw_str = raw.strip()
        try:
            raw = json.loads(raw_str)
        except json.JSONDecodeError:
            try:
                raw = ast.literal_eval(raw_str)
            except (ValueError, SyntaxError):
                return []

    turns: List[str] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                txt = item.get("text", "")
                if txt:
                    turns.append(str(txt))
            elif isinstance(item, str):
                turns.append(item)
    return turns


def build_pairs_from_turns(
    conv_id: str,
    lang: str,
    raw_turns: List[str],
    max_context_turns: int,
    min_chars: int,
    normalize_ar: bool,
) -> List[dict]:
    """Create (context -> response) pairs using up to `max_context_turns` preceding turns."""
    cleaned = [clean_text(t, lang, normalize_ar=normalize_ar) for t in raw_turns]
    cleaned = [t for t in cleaned if len(t) >= min_chars]

    pairs: List[dict] = []
    for i in range(1, len(cleaned)):
        ctx_turns = cleaned[max(0, i - max_context_turns) : i]
        response = cleaned[i]
        pairs.append(
            {
                "conv_id": conv_id,
                "lang": lang,
                "turn_idx": i,
                "context_turns": ctx_turns,
                "context": CONTEXT_SEP.join(ctx_turns),
                "last_turn": ctx_turns[-1],
                "response": response,
            }
        )
    return pairs


def load_egyptian_shawarma(
    val_ratio: float,
    seed: int,
    max_context_turns: int,
    min_chars: int,
    normalize_ar: bool,
) -> Tuple[dict, dict]:
    """Load ShawarmaChats from HF Parquet, filter Egyptian dialect, split train -> train/val by page_id."""
    print(f"[ar-EG] Loading {SHAWARMA_REPO} ...")
    ds = load_dataset(SHAWARMA_REPO)
    print(f"[ar-EG] Available splits: {list(ds.keys())}")

    # Inspect dialect labels before filtering
    train_dialects = Counter(str(x).strip() for x in ds["train"]["dialect"])
    print(f"[ar-EG] Raw train dialect distribution: {dict(train_dialects)}")

    def filter_eg(split_ds):
        return [row for row in split_ds if str(row.get("dialect", "")).strip().lower() == "egyptian"]

    eg_train_rows = filter_eg(ds["train"])
    eg_test_rows = filter_eg(ds["test"])
    print(f"[ar-EG] Filtered Egyptian dialogues -> train pool: {len(eg_train_rows)}, test: {len(eg_test_rows)}")

    if not eg_train_rows:
        raise ValueError(
            f"No rows matched dialect=='egyptian'. Found labels: {list(train_dialects.keys())}"
        )

    # Split train pool into train/val at conversation/page level to prevent leakage
    group_ids = sorted(
        {str(r.get("page_id") if r.get("page_id") is not None else f"eg_tr_{idx}")
         for idx, r in enumerate(eg_train_rows)}
    )
    rng = random.Random(seed)
    rng.shuffle(group_ids)
    n_val = max(1, int(round(len(group_ids) * val_ratio)))
    val_groups = set(group_ids[:n_val])

    splits_pairs = {"train": [], "val": [], "test": []}
    dialog_counts = {"train": 0, "val": 0, "test": 0}

    for idx, row in enumerate(eg_train_rows):
        gid = str(row.get("page_id") if row.get("page_id") is not None else f"eg_tr_{idx}")
        target_split = "val" if gid in val_groups else "train"
        turns = parse_dialogue_turns(row.get("dialogue"))
        pairs = build_pairs_from_turns(
            conv_id=f"eg_{gid}_{idx}",
            lang="ar-EG",
            raw_turns=turns,
            max_context_turns=max_context_turns,
            min_chars=min_chars,
            normalize_ar=normalize_ar,
        )
        if pairs:
            splits_pairs[target_split].extend(pairs)
            dialog_counts[target_split] += 1

    for idx, row in enumerate(eg_test_rows):
        gid = str(row.get("page_id") if row.get("page_id") is not None else f"eg_te_{idx}")
        turns = parse_dialogue_turns(row.get("dialogue"))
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

    meta = {"source": SHAWARMA_REPO, "dialogues_with_pairs": dialog_counts}
    return splits_pairs, meta


def load_english_dailydialog(
    max_context_turns: int,
    min_chars: int,
) -> Tuple[dict, dict]:
    """Load DailyDialog from HF refs/convert/parquet URLs preserving official splits."""
    print("[en] Loading roskoN/dailydialog (refs/convert/parquet) ...")
    splits_pairs = {"train": [], "val": [], "test": []}
    dialog_counts = {"train": 0, "val": 0, "test": 0}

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

    meta = {"source": "roskoN/dailydialog (refs/convert/parquet)", "dialogues_with_pairs": dialog_counts}
    return splits_pairs, meta


def deduplicate_pairs(pairs: List[dict]) -> Tuple[List[dict], int]:
    """Remove exact duplicate (lang, context, response) triples inside a split."""
    seen = set()
    kept: List[dict] = []
    removed = 0
    for p in pairs:
        key = (p["lang"], p["context"], p["response"])
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        kept.append(p)
    return kept, removed


def compute_split_stats(pairs: List[dict]) -> dict:
    """Compute per-language counts and word-length summary."""
    stats = {"total_pairs": len(pairs), "by_lang": {}}
    for lang in ("ar-EG", "en"):
        sub = [p for p in pairs if p["lang"] == lang]
        if not sub:
            stats["by_lang"][lang] = {"pairs": 0}
            continue
        ctx_lens = [len(p["context"].split()) for p in sub]
        resp_lens = [len(p["response"].split()) for p in sub]
        stats["by_lang"][lang] = {
            "pairs": len(sub),
            "avg_context_words": round(sum(ctx_lens) / len(ctx_lens), 2),
            "max_context_words": max(ctx_lens),
            "avg_response_words": round(sum(resp_lens) / len(resp_lens), 2),
            "max_response_words": max(resp_lens),
        }
    return stats


def save_jsonl(path: Path, rows: List[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare unified ar-EG + en dialogue dataset.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--max-context-turns", type=int, default=2)
    parser.add_argument("--min-chars", type=int, default=2)
    parser.add_argument("--normalize-ar", action="store_true", help="Optional Arabic alef/ya/tatweel normalization.")
    args = parser.parse_args()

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

    stats = {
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
        combined = eg_splits[split_name] + en_splits[split_name]
        deduped, removed = deduplicate_pairs(combined)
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