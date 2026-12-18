"""
TRUVI-EV — RAGTruth Dataset Downloader & Preprocessor
======================================================
Downloads official RAGTruth files (`response.jsonl` and `source_info.jsonl`)
from ParticleMedia/RAGTruth and builds:
  - data/processed/responses_processed.jsonl
  - data/processed/train.jsonl  (85% of official train responses)
  - data/processed/val.jsonl    (15% of official train responses)
  - data/processed/test.jsonl   (100% of official test responses)

Usage:
    python -m src.data.prepare_ragtruth
"""

import json
import random
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

BASE_URL = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset"
FILES = ("response.jsonl", "source_info.jsonl")
SEED = 42
VAL_RATIO = 0.15


def download_if_missing(filename: str) -> Path:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_RAW_DIR / filename
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [OK] Using cached {dest}")
        return dest
    url = f"{BASE_URL}/{filename}"
    print(f"  Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def extract_source_text(source_info_field) -> str:
    """Extract plain source passage text regardless of RAGTruth task format."""
    if isinstance(source_info_field, str):
        return source_info_field.strip()
    if isinstance(source_info_field, list):
        return "\n".join(extract_source_text(x) for x in source_info_field if x).strip()
    if isinstance(source_info_field, dict):
        if "passages" in source_info_field:
            return extract_source_text(source_info_field["passages"])
        parts = []
        for key in ("title", "context", "document", "passage", "article", "question"):
            if key in source_info_field and source_info_field[key]:
                parts.append(extract_source_text(source_info_field[key]))
        if parts:
            return "\n".join(parts).strip()
        return "\n".join(str(v) for v in source_info_field.values() if v).strip()
    return str(source_info_field or "").strip()


def load_jsonl(path: Path) -> list:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: list, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> int:
    print("=" * 70)
    print("TRUVI-EV — Downloading & Preparing RAGTruth")
    print("=" * 70)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    resp_path = download_if_missing("response.jsonl")
    src_path = download_if_missing("source_info.jsonl")

    sources_raw = load_jsonl(src_path)
    source_map = {}
    for s in sources_raw:
        sid = str(s.get("source_id", ""))
        source_map[sid] = {
            "source_text": extract_source_text(s.get("source_info", "")),
            "task_type": s.get("task_type", ""),
            "source_origin": s.get("source", ""),
        }
    print(f"  Loaded {len(source_map):,} source entries")

    responses_raw = load_jsonl(resp_path)
    print(f"  Loaded {len(responses_raw):,} raw responses")

    train_pool, test_records = [], []
    skipped_quality, skipped_empty = 0, 0
    for r in responses_raw:
        if r.get("quality", "good") != "good":
            skipped_quality += 1
            continue
        resp_text = (r.get("response") or "").strip()
        sid = str(r.get("source_id", ""))
        src = source_map.get(sid, {})
        src_text = src.get("source_text", "")
        if not resp_text or not src_text:
            skipped_empty += 1
            continue

        orig_split = r.get("split", "train")
        rec = {
            "response_id": str(r.get("id", "")),
            "source_id": sid,
            "response_text": resp_text,
            "source_text": src_text,
            "task_type": src.get("task_type", ""),
            "source_origin": src.get("source_origin", ""),
            "model": r.get("model", ""),
            "original_split": orig_split,
            "original_labels": r.get("labels", []),
        }
        if orig_split == "test":
            rec["split"] = "test"
            test_records.append(rec)
        else:
            train_pool.append(rec)

    rng = random.Random(SEED)
    indices = list(range(len(train_pool)))
    rng.shuffle(indices)
    n_val = int(round(len(train_pool) * VAL_RATIO))
    val_idx = set(indices[:n_val])

    train_records, val_records = [], []
    for i, rec in enumerate(train_pool):
        rec["split"] = "val" if i in val_idx else "train"
        (val_records if i in val_idx else train_records).append(rec)

    all_records = train_records + val_records + test_records
    save_jsonl(train_records, DATA_PROCESSED_DIR / "train.jsonl")
    save_jsonl(val_records, DATA_PROCESSED_DIR / "val.jsonl")
    save_jsonl(test_records, DATA_PROCESSED_DIR / "test.jsonl")
    save_jsonl(all_records, DATA_PROCESSED_DIR / "responses_processed.jsonl")

    print(f"  Skipped quality!=good: {skipped_quality} | empty: {skipped_empty}")
    print(f"  Saved train={len(train_records):,} | val={len(val_records):,} | test={len(test_records):,} | total={len(all_records):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
