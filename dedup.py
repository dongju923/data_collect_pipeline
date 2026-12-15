"""run.py 결과 폴더를 합쳐 MinHash로 거의 같은 문서를 제거한다.

서명과 텍스트 정규화는 FineWeb-2가 쓴 datatrove 0.10.1과 같다 (Apache-2.0, cleaning/clean/LICENSE.datatrove).
단어 5개 조각, 해시 14묶음 x 8개, xxhash 64비트이고, 약 0.72 이상의 유사도에서 중복 후보가 된다.
한 묶음이라도 서명이 같으면 중복 쌍이며, 쌍을 이어 만든 그룹마다 한 문서만 남긴다.
datatrove와 달리 그룹에서 pred_value가 가장 높은 문서를 남긴다. 같으면 더 긴 문서를 남긴다.

기본으로 bucket이 top, mid인 문서만 비교하고 저장한다. FineWeb-2를 포함하려면 run.py를 --keep-text로 실행해야 한다.
서명은 <out>/sigs/에 저장하므로 다시 실행하면 새 파일만 계산한다.

결과: <out>/kept/*.parquet (dup_group, dup_group_size 열 추가), <out>/removed/*.parquet, <out>/summary.json

예)
  python dedup.py --input results/fineweb2 results/finepdfs results/cc --out results/dedup
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xxhash
from kiwipiepy import Kiwi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "cleaning"))

from clean.punctuation import PUNCTUATION

N_GRAMS, NUM_BUCKETS, HASHES_PER_BUCKET = 5, 14, 8
NUM_HASHES = NUM_BUCKETS * HASHES_PER_BUCKET
PRIME = np.uint64((1 << 61) - 1)
_gen = np.random.RandomState(1)
A = _gen.randint(1, PRIME, dtype=np.uint64, size=(1, NUM_HASHES))
B = _gen.randint(0, PRIME, dtype=np.uint64, size=(1, NUM_HASHES))

NUMBERS = re.compile(r"\d+([.,،٫⎖⎗⎘]\d+)?")  # 문자열 패턴의 \d는 모든 문자의 숫자에 맞는다
WHITESPACE = re.compile(r"\s+")
TRANS = str.maketrans(PUNCTUATION, " " * len(PUNCTUATION))
SHINGLES_PER_STEP = 20_000  # 긴 문서의 메모리 사용량을 제한

_kiwi = None


def init_worker():
    global _kiwi
    _kiwi = Kiwi(model_type="sbg")


def simplify(text: str) -> str:
    """datatrove의 simplify_text. NFD로 한글 자모가 분리되어, Kiwi가 대체로 어절 단위로 나눈다."""
    text = NUMBERS.sub("0", text.lower()).translate(TRANS)
    text = WHITESPACE.sub(" ", text.strip())
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn").strip()


def bucket_digests(text: str) -> np.ndarray:
    """묶음 14개의 서명을 각각 64비트 값으로 줄인다. 조각이 없는 문서는 모두 0이다."""
    simple = simplify(text)
    tokens = [s for s in (simple[t.start : t.end].strip() for t in _kiwi.tokenize(simple)) if s]
    out = np.zeros(NUM_BUCKETS, np.uint64)
    if len(tokens) < N_GRAMS:
        return out
    shingles = np.fromiter((xxhash.xxh64_intdigest(" ".join(tokens[i : i + N_GRAMS]).encode()) for i in range(len(tokens) - N_GRAMS + 1)), np.uint64)
    mins = np.full(NUM_HASHES, np.iinfo(np.uint64).max, np.uint64)
    for i in range(0, len(shingles), SHINGLES_PER_STEP):
        mins = np.minimum(mins, ((shingles[i : i + SHINGLES_PER_STEP].reshape(-1, 1) * A + B) % PRIME).min(axis=0))
    for b in range(NUM_BUCKETS):
        out[b] = xxhash.xxh64_intdigest(mins[b * HASHES_PER_BUCKET : (b + 1) * HASHES_PER_BUCKET].tobytes()) or 1
    return out


def sign_file(task: tuple) -> int:
    path, sig_path, buckets = task
    names = pq.read_schema(path).names
    t = pq.read_table(path, columns=[c for c in ("text", "pred_value", "bucket") if c in names]).to_pydict()
    texts = t["text"]
    n = len(texts)
    preds = t.get("pred_value", [None] * n)
    marks = t.get("bucket", [None] * n)
    digests, meta = np.zeros((n, NUM_BUCKETS), np.uint64), np.zeros((n, 3))
    for i, (text, pred, mark) in enumerate(zip(texts, preds, marks)):
        selected = mark is None and "bucket" not in names or mark in buckets
        meta[i] = (np.nan if pred is None else pred, len(text), selected)
        if selected:
            digests[i] = bucket_digests(text)
    for suffix, data in (("sig", digests), ("meta", meta)):
        tmp = sig_path.with_suffix(f".{suffix}.tmp.npy")
        np.save(tmp, data)
        os.replace(tmp, sig_path.with_suffix(f".{suffix}.npy"))
    return n


def find_groups(sig_paths: list[Path], n: int) -> np.ndarray:
    """묶음마다 서명이 같은 문서를 이어 그룹 번호를 만든다."""
    left, right = [], []
    for b in range(NUM_BUCKETS):
        col = np.concatenate([np.load(p, mmap_mode="r")[:, b] for p in sig_paths])
        idx = np.flatnonzero(col)
        order = idx[np.argsort(col[idx], kind="stable")]
        same = col[order[:-1]] == col[order[1:]]
        left.append(order[:-1][same])
        right.append(order[1:][same])
    a, b = np.concatenate(left), np.concatenate(right)
    return connected_components(coo_matrix((np.ones(len(a), bool), (a, b)), shape=(n, n)), directed=False)[1]


def choose_kept(labels: np.ndarray, meta: np.ndarray) -> np.ndarray:
    """그룹마다 pred_value가 가장 높고, 같으면 가장 긴 문서만 남긴다. 점수가 없는 문서는 가장 낮게 본다."""
    preds = np.nan_to_num(meta[:, 0], nan=-np.inf)
    chars, selected = meta[:, 1], meta[:, 2].astype(bool)
    keep = selected.copy()
    sizes = np.bincount(labels)
    group = np.flatnonzero(selected & (sizes[labels] > 1))
    order = group[np.lexsort((-chars[group], -preds[group], labels[group]))]
    first = np.r_[True, labels[order][1:] != labels[order][:-1]] if len(order) else np.zeros(0, bool)
    keep[group] = False
    keep[order[first]] = True
    return keep


def write_parts(files: list[tuple], labels: np.ndarray, keep: np.ndarray, meta: np.ndarray, out: Path) -> list[dict]:
    selected = meta[:, 2].astype(bool)
    sizes = np.bincount(labels)
    stats = [{"input": str(p), "docs": 0, "compared": 0, "removed": 0} for p in sorted({f[0] for f in files}, key=str)]
    by_input = {s["input"]: s for s in stats}
    start = 0
    for input_dir, index, path in files:
        n = pq.ParquetFile(path).metadata.num_rows
        s = by_input[str(input_dir)]
        lab, kp, sel = labels[start : start + n], keep[start : start + n], selected[start : start + n]
        s["docs"] += n
        s["compared"] += int(sel.sum())
        s["removed"] += int((sel & ~kp).sum())
        if sel.any():
            t = pq.read_table(path)
            size = sizes[lab]
            if kp.any():
                idx = np.flatnonzero(kp)
                part = t.take(idx).append_column("dup_group", pa.array(lab[idx], pa.int64())).append_column("dup_group_size", pa.array(size[idx], pa.int64()))
                save(part, out / "kept" / f"{index:02d}_{path.stem}.parquet")
            gone = np.flatnonzero(sel & ~kp)
            if len(gone):
                row = t.take(gone).to_pydict()
                save(pa.table({"id": row.get("id", [None] * len(gone)), "url": row.get("url", [None] * len(gone)), "source": [str(input_dir)] * len(gone),
                               "dup_group": lab[gone].astype(np.int64), "pred_value": meta[start : start + n, 0][gone], "n_chars": meta[start : start + n, 1][gone].astype(np.int64)}),
                     out / "removed" / f"{index:02d}_{path.stem}.parquet")
        start += n
    return stats


def save(table: pa.Table, path: Path):
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def default_workers() -> int:
    from run import available_memory_gb

    cores, mem = os.cpu_count() or 1, available_memory_gb()
    return max(1, min(cores, int(mem / 1.5))) if mem else cores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True, help="run.py 결과 폴더 (여러 개 가능)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--buckets", nargs="+", default=["top", "mid"], help="비교하고 저장할 bucket")
    ap.add_argument("--workers", type=int, default=0, help="프로세스 수 (0이면 CPU와 메모리에 맞춰 자동)")
    args = ap.parse_args()

    out = Path(args.out)
    for d in ("kept", "removed", "sigs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    files = [(Path(d), i, f) for i, d in enumerate(args.input) for f in sorted((Path(d) / "kept").glob("*.parquet"))]
    if not files:
        sys.exit(f"결과 파일이 없습니다: {args.input}")
    for input_dir, _, f in files:
        if "text" not in pq.read_schema(f).names:
            sys.exit(f"{f}에 본문(text)이 없습니다. run.py를 --keep-text로 다시 실행하세요")

    selection = sorted(args.buckets)
    sig_paths = []
    for _, _, f in files:
        stat = f.stat()
        key = xxhash.xxh64_hexdigest(f"{f.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{selection}".encode())
        sig_paths.append(out / "sigs" / key)
    todo = [(f, sig, set(args.buckets)) for (_, _, f), sig in zip(files, sig_paths) if not sig.with_suffix(".meta.npy").exists()]
    workers = args.workers or default_workers()
    print(f"파일 {len(files)}개 (서명 계산 {len(todo)}개), 프로세스 {workers}", flush=True)

    t0 = time.time()
    if todo:
        with mp.Pool(workers, initializer=init_worker) as pool:
            done = 0
            for i, n in enumerate(pool.imap_unordered(sign_file, todo), 1):
                done += n
                if i % max(1, len(todo) // 20) == 0 or i == len(todo):
                    print(f"서명 {i}/{len(todo)} 파일, {done:,}건, {time.time() - t0:.0f}s", flush=True)

    meta = np.concatenate([np.load(p.with_suffix(".meta.npy")) for p in sig_paths])
    labels = find_groups([p.with_suffix(".sig.npy") for p in sig_paths], len(meta))
    keep = choose_kept(labels, meta)
    stats = write_parts(files, labels, keep, meta, out)

    selected = meta[:, 2].astype(bool)
    sizes = np.bincount(labels)
    summary = {"docs": int(len(meta)), "compared": int(selected.sum()), "kept": int(keep.sum()), "removed": int((selected & ~keep).sum()),
               "duplicate_groups": int(len(np.unique(labels[selected & (sizes[labels] > 1)]))), "largest_group": int(sizes[labels][selected].max()) if selected.any() else 0,
               "buckets": args.buckets, "inputs": stats, "seconds": round(time.time() - t0)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
