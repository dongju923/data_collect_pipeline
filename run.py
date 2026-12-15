"""한국어 문서 품질 선별 실행 스크립트: 문서 읽기 → (정제) → fastText 사전 필터 → 품질 분류기 → 저장.

  --source fineweb2   Hugging Face의 FineWeb-2 kor_Hang. 이미 정제된 문서라 정제 단계가 없다
  --source finepdfs   Hugging Face의 FinePDFs kor_Hang. PDF 정리와 FineWeb-2 필터를 거친다
  --source commoncrawl  --dump의 한국어 페이지. WARC에서 본문을 뽑아 FineWeb-2와 같은 정제를 한다. --exclude-from으로 이전 결과의 URL을 뺄 수 있다
  --source urls       --seeds의 사이트에서 RSS와 사이트맵으로 글을 받고, 한국어 글의 외부 링크를 --crawl-depth 단계까지 따라간다. robots.txt를 지키며, Common Crawl과 같은 정제를 한다
  --source parquet    --input의 parquet 파일이나 폴더 (text 열 필요). 정제 단계 없이 점수만 매긴다

범위: --files(파일 이름 일부), --limit(읽을 문서 수), --random-units(무작위 구간 수). 아무것도 안 주면 전체를 처리한다.
commoncrawl은 스냅샷의 색인 파일 300개를 정해진 순서로 섞어 앞에서 --index-files개를 쓴다. 파일별 페이지 목록은 <out>/pages/<dump>/에 저장하며,
--index-files를 늘려 다시 실행하면 끝난 구간은 건너뛰고 새 파일만 처리한다.
데이터는 한꺼번에 내려받지 않고 --unit-size건씩 필요한 구간만 읽는다. 끝난 구간은 건너뛰므로 다시 실행하면 이어서 한다.

자원은 자동으로 정한다. 정제 프로세스는 CPU 코어와 메모리에 맞추고(--workers로 지정 가능), GPU가 여러 개면 GPU마다 프로세스를 나눠 띄우며
(--gpus로 개수 지정), 배치 크기는 GPU 메모리에 맞춘다(--tokens-per-batch, 이전 klue 모델은 --chunks-per-batch로 지정 가능).
기본 분류기는 A.X Encoder 통째 입력 모델(--model)이다. Ampere 이상 GPU에 flash-attn이 있으면 Flash Attention 2를 쓴다.

결과는 <out>/kept/*.parquet. fasttext_value, pred_expr, pred_value, bucket(top, mid, bottom) 열이 붙는다.
bucket은 value 기준이다. top은 3.3 이상, mid 하한은 finepdfs 2.5, 그 밖의 소스(parquet 포함)는 2.75.
fastText 점수가 --prefilter(기본: finepdfs 0.5, 그 밖 1.0) 미만이면 분류기를 건너뛰고 bucket을 bottom으로 저장한다. 정제에서 제외된 문서는 <out>/rejected/.
FinePDFs는 expr이 웹보다 약하므로 선별에는 value와 bucket만 쓴다.

예)
  python run.py --source fineweb2 --files 000_00000 --limit 10000 --out results/fineweb2
  python run.py --source finepdfs --unit-size 50 --random-units 40 --out results/finepdfs
  python run.py --source commoncrawl --dump CC-MAIN-2026-43 --index-files 3 --limit 2000 --exclude-from results/fineweb2 --out results/cc
  python run.py --source urls --seeds results/cc --max-pages 2000 --exclude-from results/cc --out results/urls
  python run.py --source parquet --input kept.parquet --no-prefilter --out results/my_docs
"""

import argparse
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "cleaning"))

MODEL_REPO = "dongju923/ko-document-quality-classifier-ax"  # 이전 klue 조각 모델: dongju923/ko-document-quality-classifier
FASTTEXT_FILE = "fasttext_value.bin"
LOCAL_FASTTEXT = ROOT / "quality_classifier" / "outputs" / "train" / "fasttext" / "value.bin"
DATASETS = {
    "fineweb2": ("HuggingFaceFW/fineweb-2", "id, url, dump, date, language_score, minhash_cluster_size, text"),
    "finepdfs": ("HuggingFaceFW/finepdfs", "id, url, dump, extractor, is_truncated, page_ends, text"),
}
TOP = 3.3
MID = 2.75
MID_BY_SOURCE = {"finepdfs": 2.5}
# fastText 사전 필터 기준. 웹 라벨로 학습한 fastText는 PDF의 좋은 문서를 1.0 기준에서 약 1.1% 버리고, 0.5에서는 0.2%만 버린다
PREFILTER = 1.0
PREFILTER_BY_SOURCE = {"finepdfs": 0.5}


def available_memory_gb() -> float:
    """사용 가능한 메모리(GB). 알 수 없으면 0."""
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong), ("ullExtended", ctypes.c_ulonglong)]

            s = Status()
            s.dwLength = ctypes.sizeof(s)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return s.ullAvailPhys / 2**30
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return 0.0


def auto_workers() -> int:
    """정제 프로세스 수. Windows는 프로세스마다 모델을 따로 올려 약 5GB, Linux는 모델을 나눠 써서 약 1.5GB로 잡는다."""
    per_worker = 5.0 if sys.platform == "win32" else 1.5
    cores = os.cpu_count() or 1
    mem = available_memory_gb()
    return max(1, min(cores, int(mem / per_worker))) if mem else cores


def detect_gpus() -> int:
    import torch

    return torch.cuda.device_count()


def auto_batch(device: str, torch) -> int:
    """GPU 메모리에 맞춘 배치당 조각 수."""
    if device != "cuda":
        return 16
    gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    return 8 if gb < 3 else 16 if gb < 5 else 32 if gb < 9 else 64


def without_options(argv: list[str], names: tuple[str, ...]) -> list[str]:
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a in names:
            skip = True
        elif not a.startswith(tuple(f"{n}=" for n in names)):
            out.append(a)
    return out


def dispatch(args, n_gpus: int, workers: int) -> int:
    """GPU마다 run.py를 하나씩 띄워 구간을 나눠 처리하고, 모두 끝날 때까지 진행 상황을 출력한다."""
    logs = Path(args.out) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    base = without_options(sys.argv[1:], ("--workers", "--gpus", "--shard", "--limit", "--random-units"))
    extra = []
    if args.limit:
        extra += ["--limit", str(max(1, args.limit // n_gpus))]
    if args.random_units:
        extra += ["--random-units", str(max(1, args.random_units // n_gpus))]
    procs, paths = [], []
    for g in range(n_gpus):
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), *base, *extra, "--shard", f"{g}/{n_gpus}", "--gpus", "1",
               "--workers", str(max(1, workers // n_gpus))]
        path = logs / f"gpu{g}.log"
        paths.append(path)
        procs.append(subprocess.Popen(cmd, stdout=open(path, "w", encoding="utf-8"), stderr=subprocess.STDOUT,
                                      env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}))

    def last(path: Path) -> str:
        lines = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        return lines[-1][:140] if lines else "(시작 중)"

    shown = {}
    while any(q.poll() is None for q in procs):
        time.sleep(30)
        for g, path in enumerate(paths):
            line = last(path)
            if shown.get(g) != line:
                print(f"[gpu{g}] {line}", flush=True)
                shown[g] = line
    codes = [q.returncode for q in procs]
    print("종료 코드", codes, f"(로그: {logs})")
    return max(codes)


def bucket(v: float, source: str) -> str:
    return "top" if v >= TOP else "mid" if v >= MID_BY_SOURCE.get(source, MID) else "bottom"


class Hub:
    """Hugging Face 데이터셋의 kor_Hang 파일을 구간별로 읽는다."""

    def __init__(self, source: str, unit_size: int, files: list[str] | None):
        import duckdb

        self.duckdb = duckdb
        repo, self.cols = DATASETS[source]
        self.con = duckdb.connect()
        self.con.execute("INSTALL httpfs; LOAD httpfs;")
        base = f"https://huggingface.co/datasets/{repo}/resolve/main/"
        req = urllib.request.Request(f"https://huggingface.co/api/datasets/{repo}/tree/main/data/kor_Hang/train",
                                     headers={"User-Agent": "Mozilla/5.0"})
        paths = sorted(t["path"] for t in json.load(urllib.request.urlopen(req, timeout=60)) if t["path"].endswith(".parquet"))
        self.units = []
        for p in paths:
            stem = Path(p).stem
            if files and not any(f in stem for f in files):
                continue
            url = base + p
            total = self.con.execute(f"SELECT sum(row_group_num_rows) FROM (SELECT DISTINCT row_group_id, row_group_num_rows "
                                     f"FROM parquet_metadata('{url}'))").fetchone()[0]
            self.units += [(f"{stem}_{a:08d}", url, a, min(a + unit_size, total)) for a in range(0, total, unit_size)]

    def read(self, unit: tuple) -> list[dict]:
        _, url, start, stop = unit
        q = (f"SELECT {self.cols} FROM read_parquet('{url}', file_row_number=true) "
             f"WHERE file_row_number >= {start} AND file_row_number < {stop}")
        for i in range(5):
            try:
                cur = self.con.execute(q)
                names = [d[0] for d in cur.description]
                return [dict(zip(names, r)) for r in cur.fetchall()]
            except self.duckdb.Error:
                if i == 4:
                    raise
                time.sleep(10 * 2**i)
        return []


class LocalParquet:
    """로컬 parquet을 row group 묶음 단위로 읽는다."""

    def __init__(self, path: str, unit_size: int, files: list[str] | None):
        p = Path(path)
        paths = sorted(p.rglob("*.parquet")) if p.is_dir() else [p]
        self.units = []
        for f in paths:
            if files and not any(n in f.stem for n in files):
                continue
            meta = pq.ParquetFile(f).metadata
            cur, rows, k = [], 0, 0
            for g in range(meta.num_row_groups):
                cur.append(g)
                rows += meta.row_group(g).num_rows
                if rows >= unit_size or g == meta.num_row_groups - 1:
                    self.units.append((f"{f.stem}_{k:06d}", f, cur))
                    cur, rows, k = [], 0, k + 1

    def read(self, unit: tuple) -> list[dict]:
        return pq.ParquetFile(unit[1]).read_row_groups(unit[2]).to_pylist()


class CommonCrawl:
    """스냅샷의 한국어 페이지를 색인 파일별 목록으로 만들어 구간으로 나눈다.

    색인 파일 순서는 항상 같아서 --index-files를 늘리면 앞의 파일은 그대로 두고 새 파일만 추가된다.
    구간 이름에 스냅샷과 파일 번호가 들어가므로, 끝난 구간은 설정이 달라져도 정확히 건너뛴다.
    """

    def __init__(self, dump: str, out: Path, index_files: int, unit_size: int, exclude_from: str | None, seed: int = 20261109):
        from concurrent.futures import ThreadPoolExecutor

        from sources.common_crawl import drop_known_urls, index_files as all_files, known_url_hashes, list_korean_pages

        files = all_files(dump)
        random.Random(seed).shuffle(files)
        files = files[:index_files]
        root = out / "pages" / dump
        root.mkdir(parents=True, exist_ok=True)
        todo = [(i, f) for i, f in enumerate(files) if not (root / f"{i:03d}.parquet").exists()]
        known = known_url_hashes(exclude_from) if exclude_from and todo else None
        if not exclude_from:
            print("URL을 제외하지 않습니다. FineWeb-2 결과와 겹치지 않게 하려면 --exclude-from을 지정하세요", flush=True)

        def build(item: tuple):
            i, f = item
            pages = list_korean_pages([f])
            if known is not None:
                pages = drop_known_urls(pages, known)
            random.Random(seed + i).shuffle(pages)
            for page in pages:
                page["dump"] = dump
                page["fetch_time"] = str(page["fetch_time"])
            path = root / f"{i:03d}.parquet"
            tmp = path.with_suffix(".tmp")
            pq.write_table(pa.Table.from_pylist(pages), tmp, compression="zstd")
            tmp.rename(path)

        t0 = time.time()
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(build, todo))
        self.units, total = [], 0
        for i in range(len(files)):
            path = root / f"{i:03d}.parquet"
            n = pq.ParquetFile(path).metadata.num_rows
            total += n
            self.units += [(f"{dump}_{i:03d}_{a:08d}", path, a, min(a + unit_size, n)) for a in range(0, n, unit_size)]
        random.Random(seed).shuffle(self.units)
        print(f"색인 파일 {len(files)}개 (새로 읽음 {len(todo)}개), 페이지 {total:,}건 ({time.time() - t0:.0f}s)", flush=True)

    def read(self, unit: tuple) -> list[dict]:
        return pq.read_table(unit[1]).slice(unit[2], unit[3] - unit[2]).to_pylist()


class UrlCrawl:
    """사이트를 돌며 HTML을 <out>/pages/urls/에 모은 뒤 구간으로 나눈다. GPU별 프로세스(--shard)는 이미 모은 페이지만 읽는다."""

    def __init__(self, args, out: Path):
        root = out / "pages" / "urls"
        if args.shard == "0/1":
            from clean.url_filter import UrlFilter
            from sources.common_crawl import known_url_hashes
            from sources.crawl import CrawlOptions, Crawler, read_seeds

            options = CrawlOptions(args.max_pages, args.max_per_host, args.crawl_depth, args.crawl_delay, args.crawl_threads, args.crawl_seconds, args.user_agent)
            crawler = Crawler(root, options, UrlFilter(), known_url_hashes(args.exclude_from) if args.exclude_from else None)
            crawler.add_seeds(read_seeds(args.seeds))
            crawler.run()
        self.units = []
        for f in sorted(root.glob("[0-9]*.parquet")):
            n = pq.ParquetFile(f).metadata.num_rows
            self.units += [(f"urls_{f.stem}_{a:08d}", f, a, min(a + args.unit_size, n)) for a in range(0, n, args.unit_size)]

    def read(self, unit: tuple) -> list[dict]:
        return pq.read_table(unit[1]).slice(unit[2], unit[3] - unit[2]).to_pylist()


class FastTextScorer:
    def __init__(self, path: str | None):
        import fasttext

        if path is None:
            if LOCAL_FASTTEXT.exists():
                path = LOCAL_FASTTEXT
            else:
                from huggingface_hub import hf_hub_download

                path = hf_hub_download(MODEL_REPO, FASTTEXT_FILE)
        path = Path(path).resolve()
        cwd = os.getcwd()
        os.chdir(path.parent)  # fastText는 Windows에서 한글 경로를 못 연다
        try:
            self.model = fasttext.load_model(path.name)
        finally:
            os.chdir(cwd)

    def score(self, text: str) -> float:
        line = " ".join(text.split()) + "\n"
        return float(sum(p * int(lab.replace("__label__", "")) for p, lab in self.model.f.predict(line, 5, 0.0, "strict")))


class Classifier:
    """품질 분류기. A.X 통째 입력 모델(ko_doc_quality_ax)과 이전 klue 조각 모델을 모두 받는다."""

    def __init__(self, repo: str, chunks_per_batch: int, tokens_per_batch: int):
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.ax = AutoConfig.from_pretrained(repo, trust_remote_code=True).model_type == "ko_doc_quality_ax"
        name = torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"
        if self.ax:
            attn = "flash_attention_2" if self.device == "cuda" and flash_attention_ok(torch) else "sdpa"
            self.model = AutoModel.from_pretrained(repo, trust_remote_code=True, attn_implementation=attn).to(self.device).eval()
            self.tokens_per_batch = tokens_per_batch or auto_tokens(self.device, torch)
            print(f"분류기: {repo} ({name}, {attn}, 배치당 토큰 {self.tokens_per_batch})", flush=True)
        else:
            self.model = AutoModel.from_pretrained(repo, trust_remote_code=True).to(self.device).eval()
            self.chunks_per_batch = chunks_per_batch or auto_batch(self.device, torch)
            print(f"분류기: {repo} ({name}, 배치당 조각 {self.chunks_per_batch}개)", flush=True)

    def score(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []
        if self.ax:  # 모델 코드가 bf16 autocast를 직접 건다 (bf16이 안 되는 GPU는 float32)
            return self.model.score(texts, self.tok, tokens_per_batch=self.tokens_per_batch)
        with self.torch.autocast(self.device, dtype=self.torch.float16, enabled=self.device == "cuda"):
            return self.model.score(texts, self.tok, chunks_per_batch=self.chunks_per_batch)


def flash_attention_ok(torch) -> bool:
    """Flash Attention 2는 Ampere(계산 능력 8.0) 이상 GPU와 flash-attn 패키지가 있어야 한다."""
    if torch.cuda.get_device_capability(0)[0] < 8:
        return False
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return False
    return True


def auto_tokens(device: str, torch) -> int:
    """A.X 모델의 배치당 토큰 수 (패딩 포함). 16,384토큰 문서 하나는 항상 들어간다."""
    if device != "cuda":
        return 16384
    gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    return 16384 if gb < 12 else 32768 if gb < 24 else 65536


def clean_rows(pool, rows: list[dict], work) -> tuple[list[dict], list[dict]]:
    kept, rejected = [], []
    for good, bad in pool.imap(work, rows, chunksize=4):
        (kept if good else rejected).append(good or bad)
    return kept, rejected


def save(rows: list[dict], path: Path):
    if rows:
        tmp = path.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
        tmp.rename(path)


def main():
    ap = argparse.ArgumentParser(description="한국어 문서 정제와 품질 점수 매기기")
    ap.add_argument("--source", required=True, choices=["fineweb2", "finepdfs", "commoncrawl", "urls", "parquet"])
    ap.add_argument("--seeds", nargs="+", default=None, help="urls: 시작 사이트. URL, 줄마다 URL이 적힌 파일, url 열이 있는 parquet, run.py 결과 폴더")
    ap.add_argument("--max-pages", type=int, default=2000, help="urls: 저장할 전체 쪽 수")
    ap.add_argument("--max-per-host", type=int, default=100, help="urls: 사이트 하나에서 받을 쪽 수")
    ap.add_argument("--crawl-depth", type=int, default=2, help="urls: 외부 링크를 따라갈 단계 수 (0이면 시작 사이트만)")
    ap.add_argument("--crawl-delay", type=float, default=2.0, help="urls: 같은 도메인에 보내는 요청 간격(초). 사이트의 Crawl-delay가 더 길면 그 값을 쓴다")
    ap.add_argument("--crawl-threads", type=int, default=16, help="urls: 동시에 처리할 사이트 수")
    ap.add_argument("--crawl-seconds", type=int, default=3600, help="urls: 이 시간이 지나면 새 사이트를 시작하지 않음")
    ap.add_argument("--user-agent", default="KoDocCollector/0.1", help="urls: 요청에 쓸 이름")
    ap.add_argument("--crawl-only", action="store_true", help="urls: 글만 받고 정제와 채점은 하지 않음. 나중에 같은 --out으로 옵션 없이 실행하면 이어서 처리")
    ap.add_argument("--input", default=None, help="--source parquet의 파일 또는 폴더")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", default=None, help="--source commoncrawl의 스냅샷 (예: CC-MAIN-2026-43)")
    ap.add_argument("--index-files", type=int, default=1, help="commoncrawl: 무작위로 고를 색인 파일 수 (스냅샷당 300개)")
    ap.add_argument("--exclude-from", default=None, help="commoncrawl, urls: 이 실행 결과 폴더에 있는 URL을 뺌 (예: results/fineweb2)")
    ap.add_argument("--extract-timeout", type=float, default=1.0, help="commoncrawl, urls: 문서당 본문 추출 시간 제한(초). Linux만 적용")
    ap.add_argument("--files", nargs="*", default=None, help="처리할 파일 이름 일부 (예: 000_00000)")
    ap.add_argument("--limit", type=int, default=0, help="읽을 문서 수 (0이면 전부)")
    ap.add_argument("--random-units", type=int, default=0, help="전체에서 무작위로 고른 구간 수")
    ap.add_argument("--unit-size", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=0, help="정제 프로세스 수 (0이면 CPU·메모리에 맞춰 자동)")
    ap.add_argument("--gpus", type=int, default=0, help="채점에 쓸 GPU 수 (0이면 전부)")
    ap.add_argument("--prefilter", type=float, default=None, help="fastText value가 이 값 미만이면 분류기를 건너뜀 (기본: finepdfs 0.5, 그 밖 1.0)")
    ap.add_argument("--no-prefilter", action="store_true")
    ap.add_argument("--no-score", action="store_true", help="fastText까지만 실행 (GPU 불필요)")
    ap.add_argument("--fasttext-model", default=None)
    ap.add_argument("--model", default=MODEL_REPO, help="Hugging Face 저장소 또는 로컬 폴더")
    ap.add_argument("--chunks-per-batch", type=int, default=0, help="이전 klue 조각 모델의 배치당 조각 수 (0이면 GPU 메모리에 맞춰 자동)")
    ap.add_argument("--tokens-per-batch", type=int, default=0, help="A.X 모델의 배치당 토큰 수 (0이면 GPU 메모리에 맞춰 자동)")
    ap.add_argument("--keep-text", action="store_true", help="fineweb2 결과에 본문 포함")
    ap.add_argument("--shard", default="0/1", help="i/n: 구간을 n개로 나눠 i번째 몫만 처리")
    ap.add_argument("--max-seconds", type=int, default=0, help="이 시간이 지나면 새 구간을 시작하지 않음")
    ap.add_argument("--resume", default=None, help="이전 실행의 결과 폴더. 그 안의 done 표시가 있는 구간은 건너뜀")
    ap.add_argument("--shuffle", action="store_true", help="구간 순서를 섞음 (중간에 멈춰도 전체에서 고르게 처리됨, 순서는 항상 같음)")
    args = ap.parse_args()
    if args.source == "parquet" and not args.input:
        sys.exit("--source parquet에는 --input이 필요합니다")
    if args.source == "commoncrawl" and not args.dump:
        sys.exit("--source commoncrawl에는 --dump가 필요합니다")
    if args.source == "urls" and not args.seeds:
        sys.exit("--source urls에는 --seeds가 필요합니다")
    if args.no_prefilter and args.no_score and args.source in ("fineweb2", "parquet"):
        sys.exit("--no-prefilter와 --no-score를 함께 쓰면 할 일이 없습니다")

    out = Path(args.out)
    for d in ("kept", "rejected", "done"):
        (out / d).mkdir(parents=True, exist_ok=True)
    if args.source == "parquet":
        reader = LocalParquet(args.input, args.unit_size, args.files)
    elif args.source == "commoncrawl":
        reader = CommonCrawl(args.dump, out, args.index_files, args.unit_size, args.exclude_from)
    elif args.source == "urls":
        reader = UrlCrawl(args, out)
        if args.crawl_only:
            print(f"수집 완료: {out / 'pages' / 'urls'}", flush=True)
            return
    else:
        reader = Hub(args.source, args.unit_size, args.files)
    needs_cleaning = args.source in ("finepdfs", "commoncrawl", "urls")
    workers = args.workers or (auto_workers() if needs_cleaning else 1)
    n_gpus = 0 if args.no_score else detect_gpus()
    use_gpus = min(args.gpus, n_gpus) if args.gpus else n_gpus
    if needs_cleaning:
        print(f"CPU 코어 {os.cpu_count()}개, 여유 메모리 {available_memory_gb():.0f}GB -> 정제 프로세스 {workers}개", flush=True)
    if not args.no_score:
        print(f"GPU {n_gpus}개 중 {use_gpus}개 사용" if n_gpus else "GPU가 없어 CPU로 채점합니다. 많이 느립니다", flush=True)
    if use_gpus > 1 and args.shard == "0/1":
        sys.exit(dispatch(args, use_gpus, workers))

    i, n = map(int, args.shard.split("/"))
    done = {p.name for p in (out / "done").iterdir()}
    if args.resume:
        done |= {p.name for p in Path(args.resume).rglob("done/*")}
    units = list(reader.units)
    if args.shuffle:
        random.Random(20261109).shuffle(units)
    mine = [u for u in units[i::n] if u[0] not in done]
    if args.random_units:
        mine = random.Random(20261109).sample(mine, min(args.random_units, len(mine)))
    print(f"구간 전체 {len(reader.units):,}, 끝남 {len(done):,}, 이번 처리 {len(mine):,}", flush=True)

    fast = None if args.no_prefilter else FastTextScorer(args.fasttext_model)
    pool, work = None, None
    if needs_cleaning:
        from sources.workers import cc_work, init_worker, pdf_work, url_work

        work = {"finepdfs": pdf_work, "commoncrawl": cc_work, "urls": url_work}[args.source]
        ctx = mp.get_context("fork" if sys.platform != "win32" else "spawn")
        if ctx.get_start_method() == "fork":
            init_worker(args.extract_timeout)  # 프로세스끼리 모델 메모리를 나눠 쓰도록 먼저 올린다
        pool = ctx.Pool(workers, initializer=init_worker, initargs=(args.extract_timeout,))
    clf = None if args.no_score else Classifier(args.model, args.chunks_per_batch, args.tokens_per_batch)  # GPU는 프로세스를 만든 뒤에 초기화
    prefilter = args.prefilter if args.prefilter is not None else PREFILTER_BY_SOURCE.get(args.source, PREFILTER)

    t0, n_read, n_kept = time.time(), 0, 0
    counts = {"top": 0, "mid": 0, "bottom": 0}
    for u, unit in enumerate(mine):
        if args.max_seconds and time.time() - t0 > args.max_seconds:
            print(f"시간 제한으로 중단: {u}/{len(mine)} 구간 완료", flush=True)
            break
        if args.limit and n_read >= args.limit:
            break
        rows = reader.read(unit)
        if args.limit:
            rows = rows[: args.limit - n_read]
        n_read += len(rows)
        rows, rejected = clean_rows(pool, rows, work) if pool else (rows, [])

        passed = []
        for r in rows:
            r.update(fasttext_value=None, pred_expr=None, pred_value=None, bucket=None)
            if fast:
                r["fasttext_value"] = fast.score(r["text"])
            if fast and r["fasttext_value"] < prefilter:
                r["bucket"] = "bottom"
            else:
                passed.append(r)
        if clf:
            for r, s in zip(passed, clf.score([r["text"] for r in passed])):
                r.update(pred_expr=s["expr"], pred_value=s["value"], bucket=bucket(s["value"], args.source))
        for r in rows:
            if r["bucket"]:
                counts[r["bucket"]] += 1
            if args.source == "fineweb2" and not args.keep_text:
                del r["text"]
        n_kept += len(rows)
        save(rows, out / "kept" / f"{unit[0]}.parquet")
        save(rejected, out / "rejected" / f"{unit[0]}.parquet")
        (out / "done" / unit[0]).touch()
        print(f"{u + 1}/{len(mine)} {unit[0]} 읽음 {n_read:,} 저장 {n_kept:,} {counts} {time.time() - t0:.0f}s", flush=True)
    if pool:
        pool.close()
    print(f"완료: 읽음 {n_read:,}건, 저장 {n_kept:,}건, {counts}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
