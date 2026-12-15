"""Common Crawl에서 한국어 페이지 목록을 만들고 원본 응답을 받아 온다.

페이지 목록은 스냅샷의 columnar index(parquet)에서 뽑는다. URL 하나를 찾을 때는 인덱스 API 서버가 자주 시간 초과가 나므로
공개된 색인 파일을 직접 쓴다: cluster.idx(스냅샷당 하나, cache/에 저장)로 구역을 찾고 cdx 파일의 그 구역만 받는다.
WARC는 해당 구간만 HTTP range로 받아 warcio로 푼다. 요청은 data.commoncrawl.org로만 보낸다.
"""

import bisect
import gzip
import io
import json
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import duckdb
from warcio.archiveiterator import ArchiveIterator

DATA = "https://data.commoncrawl.org/{path}"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; doc-cleaning-test)"}
CACHE = Path(__file__).resolve().parents[1] / "cache"
WWW = re.compile(r"^www\d*\.")
HTML_TYPES = ("text/html", "application/xhtml+xml")


def _open(path: str, headers: dict | None = None):
    return urllib.request.urlopen(urllib.request.Request(DATA.format(path=path), headers={**HEADERS, **(headers or {})}),
                                  timeout=120)


def _range(path: str, start: int, length: int, tries: int = 5) -> bytes:
    for i in range(tries):
        try:
            with _open(path, {"Range": f"bytes={start}-{start + length - 1}"}) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or i == tries - 1:
                raise
        except urllib.error.URLError:
            if i == tries - 1:
                raise
        time.sleep(5 * 2**i)
    raise RuntimeError("unreachable")


def index_files(dump: str, max_files: int | None = None) -> list[str]:
    """columnar index 파일 경로 목록 (subset=warc만)."""
    for i in range(5):  # 일시적인 네트워크 오류는 다시 시도한다
        try:
            with _open(f"crawl-data/{dump}/cc-index-table.paths.gz") as r:
                paths = gzip.decompress(r.read()).decode("utf-8").splitlines()
            break
        except urllib.error.URLError:
            if i == 4:
                raise
            time.sleep(5 * 2**i)
    paths = [p for p in paths if "subset=warc" in p]
    return paths[:max_files] if max_files else paths


def list_korean_pages(paths: list[str]) -> list[dict]:
    """주 언어가 한국어이고 응답이 정상인 HTML 페이지. 필요한 열만 HTTP range로 읽는다."""
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    urls = [DATA.format(path=p) for p in paths]
    types = ", ".join(f"'{t}'" for t in HTML_TYPES)
    cur = con.execute(f"""
        SELECT url, fetch_time, warc_filename AS filename, warc_record_offset AS "offset", warc_record_length AS length
        FROM read_parquet({urls!r})
        WHERE fetch_status = 200 AND content_mime_detected IN ({types})
          AND split_part(content_languages, ',', 1) = 'kor'
    """)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def known_url_hashes(results_dir):
    """이전 실행 결과(<results_dir>/kept/*.parquet)에 있는 URL의 정규화 해시."""
    import numpy as np
    import pyarrow.parquet as pq
    from sources.urlnorm import url_hash

    files = sorted((Path(results_dir) / "kept").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"{results_dir}/kept에 결과 파일이 없습니다")
    parts = [np.array([url_hash(u) for u in pq.read_table(f, columns=["url"])["url"].to_pylist()], np.uint64) for f in files]
    return np.unique(np.concatenate(parts))


def drop_known_urls(pages: list[dict], known) -> list[dict]:
    import numpy as np
    from sources.urlnorm import url_hash

    if not pages:
        return pages
    hashes = np.array([url_hash(p["url"]) for p in pages], np.uint64)
    return [p for p, seen in zip(pages, np.isin(hashes, known)) if not seen]


def surt_key(url: str) -> str:
    """색인의 정렬 키. 정확한 일치는 색인 안의 url로 다시 확인하므로, 구역을 찾을 정도면 된다."""
    p = urlsplit(url)
    host = ",".join(reversed(WWW.sub("", (p.hostname or "").lower()).split(".")))
    query = "&".join(sorted(p.query.lower().split("&"))) if p.query else ""
    return f"{host})/{p.path.lstrip('/').lower()}" + (f"?{query}" if query else "")


class CrawlIndex:
    """스냅샷 하나의 색인. 처음 쓸 때 cluster.idx를 받아 cache/<dump>/에 저장한다."""

    def __init__(self, dump: str):
        self.dump = dump
        path = CACHE / dump / "cluster.idx"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with _open(f"cc-index/collections/{dump}/indexes/cluster.idx") as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            tmp.rename(path)
        self.keys, self.blocks = [], []
        with open(path, encoding="utf-8") as f:
            for line in f:
                key, shard, offset, length, _ = line.rstrip("\n").split("\t")
                self.keys.append(key)
                self.blocks.append((shard, int(offset), int(length)))

    def lookup(self, url: str, warc_name: str | None = None) -> dict | None:
        """상태 200이고 url이 같은 기록을 찾는다. warc_name을 주면 그 WARC 파일의 기록을 고른다."""
        i = max(bisect.bisect_right(self.keys, surt_key(url) + " ") - 1, 0)
        shard, offset, length = self.blocks[i]
        block = gzip.decompress(_range(f"cc-index/collections/{self.dump}/indexes/{shard}", offset, length))
        for line in block.decode("utf-8", errors="replace").splitlines():
            rec = json.loads(line.split(" ", 2)[2])
            if rec.get("url") == url and rec.get("status") == "200" and (not warc_name or rec["filename"].endswith(warc_name)):
                return rec
        return None


def fetch_record(record: dict) -> dict | None:
    """기록의 WARC 구간을 받아 {"body", "id", "date"}를 돌려준다 (전송 인코딩은 warcio가 푼다)."""
    raw = _range(record["filename"], int(record["offset"]), int(record["length"]))
    for rec in ArchiveIterator(io.BytesIO(raw)):
        if rec.rec_type == "response":
            return {"body": rec.content_stream().read(), "id": rec.rec_headers.get("WARC-Record-ID"),
                    "date": rec.rec_headers.get("WARC-Date")}
    return None


def fetch_html(record: dict) -> bytes | None:
    got = fetch_record(record)
    return got["body"] if got else None
