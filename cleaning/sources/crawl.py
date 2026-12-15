"""외부 URL 수집. 시작 사이트에서 RSS와 사이트맵으로 글을 받고, 한국어 글의 외부 링크를 따라 다음 사이트로 넘어간다.

사이트마다 robots.txt를 먼저 읽고 허용된 주소만 받는다. 같은 도메인에는 요청 간격(--crawl-delay와 사이트의 Crawl-delay 중 큰 값)을 지키고,
429나 503을 받으면 그 사이트를 그만둔다. 로그인이나 접근 제한을 우회하지 않는다. 사설망 주소와 FineWeb-2 URL 차단 목록에 있는 사이트는 받지 않는다.

진행 상태는 <root>/state.sqlite에 저장하므로 같은 폴더로 다시 실행하면 끝나지 않은 사이트부터 잇는다.
받은 HTML은 <root>/NNNNNN.parquet에 저장하고, 본문 추출부터는 Common Crawl과 같은 정제를 거친다.
"""

import ipaddress
import json
import random
import re
import socket
import sqlite3
import threading
import time
import urllib.robotparser
import zlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests
import tldextract
import xxhash
from lxml import etree, html as lxml_html

from sources.html import decode_html

MAX_HTML_BYTES = 5_000_000
MAX_FEED_BYTES = 10_000_000
MAX_SITEMAP_BYTES = 50_000_000
MAX_ROBOTS_BYTES = 500_000
MAX_REDIRECTS = 5
MAX_DOWNLOAD_SECONDS = 60
MAX_SITEMAP_FILES = 5
MAX_CROSS_LINKS = 50  # 사이트 하나에서 다음 단계로 넘기는 외부 사이트 수
MAX_CRAWL_DELAY = 60  # 이보다 긴 Crawl-delay를 요구하는 사이트는 건너뛴다
MAX_FOREIGN_FIRST = 10  # 처음부터 이만큼 연속으로 한국어가 아니면 그 사이트를 그만둔다
MIN_HANGUL_RATIO = 0.3
FLUSH_PAGES, FLUSH_BYTES, FLUSH_HOSTS = 500, 200_000_000, 50
FEED_PATHS = ("/rss", "/feed", "/rss.xml", "/feed.xml", "/atom.xml", "/index.xml")
FEED_TYPES = ("application/rss+xml", "application/atom+xml")
SKIP_EXT = re.compile(r"\.(?:pdf|hwp|hwpx|docx?|xlsx?|pptx?|zip|rar|7z|gz|tar|exe|dmg|apk|jpe?g|png|gif|webp|svg|ico|bmp|mp[34]|avi|mov|wmv|wav|css|js)$", re.I)
SKIP_DOMAINS = {"facebook.com", "twitter.com", "x.com", "instagram.com", "youtube.com", "youtu.be", "google.com", "apple.com", "kakao.com", "linkedin.com", "pinterest.com", "tiktok.com"}
HANGUL = re.compile(r"[가-힣]")
TAGS = re.compile(r"<(script|style)\b.*?</\1\s*>|<[^>]+>", re.I | re.S)
_extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)  # 내장 목록만 쓴다


class Skip(Exception):
    def __init__(self, reason: str, target: str | None = None):
        super().__init__(reason)
        self.reason, self.target = reason, target


@dataclass
class CrawlOptions:
    max_pages: int = 2000
    max_per_host: int = 100
    depth: int = 2
    delay: float = 2.0
    threads: int = 16
    seconds: int = 3600
    user_agent: str = "KoDocCollector/0.1"


@dataclass
class Site:
    host: str
    base: str
    domain: str
    delay: float
    robots: urllib.robotparser.RobotFileParser


def host_key(url: str) -> str | None:
    try:
        parts = urlsplit(url)
        host, port = (parts.hostname or "").rstrip(".").lower(), parts.port
    except ValueError:
        return None
    if not host or parts.scheme not in ("http", "https"):
        return None
    host = host[4:] if host.startswith("www.") else host
    return host if port in (None, 80, 443) else f"{host}:{port}"


def domain_of(host: str) -> str:
    name = host.split(":")[0]
    parts = _extract(name)
    return f"{parts.domain}.{parts.suffix}" if parts.domain and parts.suffix else name


def read_seeds(items: list[str]) -> list[str]:
    """URL, 줄마다 URL이 적힌 파일, url 열이 있는 parquet, run.py 결과 폴더를 받는다."""
    urls = []
    for item in items:
        p = Path(item)
        if item.startswith(("http://", "https://")):
            urls.append(item)
        elif p.is_dir():
            for f in sorted((p / "kept").glob("*.parquet")):
                urls += pq.read_table(f, columns=["url"])["url"].to_pylist()
        elif p.suffix == ".parquet":
            urls += pq.read_table(p, columns=["url"])["url"].to_pylist()
        elif p.is_file():
            urls += [s.strip() for s in p.read_text(encoding="utf-8").splitlines() if s.strip() and not s.startswith("#")]
        else:
            raise FileNotFoundError(item)
    return urls


def is_korean(content: str) -> bool:
    text = TAGS.sub(" ", content)
    letters = sum(c.isalpha() for c in text)
    return letters > 0 and len(HANGUL.findall(text)) / letters >= MIN_HANGUL_RATIO


def absolute(base: str, href: str) -> str | None:
    try:
        return urldefrag(urljoin(base, href.strip())).url
    except ValueError:
        return None


def parse_html(content: str, base: str) -> tuple[list[str], list[str]]:
    """(피드 주소, 링크 주소)를 돌려준다."""
    try:
        root = lxml_html.fromstring(content.encode("utf-8", "ignore"), parser=lxml_html.HTMLParser(encoding="utf-8"))
    except (etree.ParserError, ValueError):
        return [], []
    feeds = [absolute(base, x.get("href")) for x in root.iterfind(".//link[@href]")
             if "alternate" in (x.get("rel") or "").lower() and (x.get("type") or "").lower() in FEED_TYPES]
    links = [absolute(base, x.get("href")) for x in root.iterfind(".//a[@href]")]
    return [u for u in feeds if u], [u for u in links if u]


def parse_xml(body: bytes) -> etree._Element | None:
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True, huge_tree=False)
    try:
        return etree.fromstring(body, parser=parser)
    except (etree.XMLSyntaxError, ValueError):
        return None


def local(el) -> str:
    return etree.QName(el).localname.lower() if isinstance(el.tag, str) else ""


def feed_links(body: bytes, base: str) -> list[str]:
    root = parse_xml(body)
    if root is None:
        return []
    out = []
    for item in root.iter():
        if local(item) not in ("item", "entry"):
            continue
        for child in item:
            if local(child) != "link":
                continue
            href = child.get("href") if child.get("href") else (child.text or "").strip()
            if href and child.get("rel", "alternate") == "alternate":
                out.append(urljoin(base, href))
                break
    return out


def sitemap_links(body: bytes) -> tuple[list[str], list[str]]:
    """(하위 사이트맵, 글 주소)를 돌려준다."""
    root = parse_xml(body)
    if root is None:
        return [], []
    locs = [(c.text or "").strip() for c in root.iter() if local(c) == "loc" and c.text]
    return (locs, []) if local(root) == "sitemapindex" else ([], locs)


def gunzip(body: bytes, limit: int) -> bytes:
    if body[:2] != b"\x1f\x8b":
        return body
    z = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out = z.decompress(body, limit + 1)
    if len(out) > limit:
        raise Skip("too_large")
    return out


class Crawler:
    def __init__(self, root: Path, options: CrawlOptions, url_filter=None, known: np.ndarray | None = None, allow_private: bool = False):
        self.root, self.opt, self.url_filter, self.known, self.allow_private = root, options, url_filter, known, allow_private
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "state.sqlite")
        self.db.execute("CREATE TABLE IF NOT EXISTS hosts (host TEXT PRIMARY KEY, depth INTEGER, status TEXT, seed TEXT)")
        self.db.execute("UPDATE hosts SET status='pending' WHERE status='running'")
        self.db.commit()
        self.lock = threading.Lock()
        self.next_slot: dict[str, float] = {}
        self.public: dict[str, str | None] = {}
        self.local = threading.local()
        self.saved = sum(pq.ParquetFile(f).metadata.num_rows for f in self.root.glob("*.parquet"))
        self.reserved = 0
        self.deadline = float("inf")
        self.stats: dict[str, int] = {}
        self.buffer, self.finished, self.buffer_bytes = [], [], 0

    def session(self) -> requests.Session:
        if not hasattr(self.local, "s"):
            self.local.s = requests.Session()
            self.local.s.headers.update({"User-Agent": self.opt.user_agent, "Accept-Language": "ko,en;q=0.5"})
        return self.local.s

    def count(self, key: str, n: int = 1):
        with self.lock:
            self.stats[key] = self.stats.get(key, 0) + n

    def add_seeds(self, urls: list[str]):
        hosts = {}
        for u in urls:
            h = host_key(u)
            if h and h not in hosts:
                hosts[h] = urlsplit(u).scheme
        self.db.executemany("INSERT OR IGNORE INTO hosts VALUES (?, 0, 'pending', ?)", list(hosts.items()))
        self.db.commit()
        print(f"시작 사이트 {len(hosts):,}개", flush=True)

    def reserve(self) -> bool:
        with self.lock:
            if self.saved + self.reserved >= self.opt.max_pages:
                return False
            self.reserved += 1
            return True

    def settle(self, stored: bool):
        with self.lock:
            self.reserved -= 1
            self.saved += int(stored)

    def check_public(self, host: str):
        """사설망이나 내부 주소로 향하는 요청을 막는다."""
        name = host.split(":")[0]
        if name not in self.public:
            try:
                ips = {ipaddress.ip_address(i[4][0].split("%")[0]) for i in socket.getaddrinfo(name, None)}
                result = None if ips and all(ip.is_global for ip in ips) else "not_public"
            except (OSError, ValueError):
                result = "dns_error"
            with self.lock:
                self.public[name] = result
        if self.public[name]:
            raise Skip(self.public[name])

    def wait_turn(self, domain: str, delay: float):
        with self.lock:
            now = time.monotonic()
            at = max(now, self.next_slot.get(domain, 0.0))
            self.next_slot[domain] = at + delay
        if at > now:
            time.sleep(at - now)

    def download(self, url: str, limit: int, domain: str, delay: float, robots=None) -> tuple[int, str, str, bytes]:
        """리다이렉트를 직접 따라가며 받는다. 같은 사이트 안의 이동만 허용하고, 이동할 때마다 robots.txt와 요청 간격을 지킨다."""
        host = host_key(url)
        for _ in range(MAX_REDIRECTS + 1):
            target = host_key(url)
            if not target:
                raise Skip("bad_url")
            if target != host:
                raise Skip("redirect_other_host", url)
            if robots is not None and not robots.can_fetch(self.opt.user_agent, url):
                raise Skip("robots_disallow")
            if not self.allow_private:
                self.check_public(target)
            self.wait_turn(domain, delay)
            try:
                with self.session().get(url, stream=True, timeout=(10, 20), allow_redirects=False) as r:
                    if r.is_redirect:
                        url = absolute(url, r.headers.get("location", "")) or ""
                        continue
                    chunks, size, start = [], 0, time.monotonic()
                    if r.status_code == 200:
                        for chunk in r.iter_content(65536):
                            size += len(chunk)
                            if size > limit:
                                raise Skip("too_large")
                            if time.monotonic() - start > MAX_DOWNLOAD_SECONDS:
                                raise Skip("too_slow")
                            chunks.append(chunk)
                    return r.status_code, url, r.headers.get("content-type", "").lower(), b"".join(chunks)
            except requests.RequestException as e:
                raise Skip(f"network_{type(e).__name__}") from e
        raise Skip("too_many_redirects")

    def fetch(self, site: Site, url: str, limit: int) -> tuple[str, str, bytes]:
        status, final, ctype, body = self.download(url, limit, site.domain, site.delay, site.robots)
        if status in (429, 503):
            raise Skip("rate_limited")
        if status != 200:
            raise Skip(f"http_{status}")
        return final, ctype, body

    def open_site(self, host: str, scheme: str) -> Site:
        domain = domain_of(host)
        last = "unreachable"
        bases = [f"{sch}://{name}" for sch in dict.fromkeys(((scheme or "https"), "https", "http")) for name in (host, f"www.{host}")]
        for base in bases:
            try:
                status, final, _, body = self.download(f"{base}/robots.txt", MAX_ROBOTS_BYTES, domain, self.opt.delay)
            except Skip as e:
                if e.reason in ("not_public", "redirect_other_host"):
                    raise
                last = e.reason
                continue
            robots = urllib.robotparser.RobotFileParser()
            if status == 200:
                robots.parse(body.decode("utf-8", "ignore").splitlines())
            elif status in (401, 403):
                raise Skip("robots_forbidden")
            elif status == 429:
                raise Skip("rate_limited")
            elif 400 <= status < 500:
                robots.parse([])  # robots.txt가 없으면 허용
            else:
                raise Skip("robots_unavailable")
            crawl_delay = float(robots.crawl_delay(self.opt.user_agent) or 0)
            if crawl_delay > MAX_CRAWL_DELAY:
                raise Skip("crawl_delay_too_long")
            parts = urlsplit(final)
            return Site(host, f"{parts.scheme}://{parts.netloc}", domain, max(self.opt.delay, crawl_delay), robots)
        raise Skip(last)

    def is_over(self) -> bool:
        with self.lock:
            return time.time() > self.deadline or self.saved + self.reserved >= self.opt.max_pages

    def stop_if_over(self):
        """쪽 수나 시간이 다 차면 글을 받기 전의 사이트는 멈추고, 다음 실행에서 처음부터 처리한다."""
        if self.is_over():
            raise Skip("paused")

    def usable(self, url: str) -> bool:
        if not url.startswith(("http://", "https://")) or SKIP_EXT.search(urlsplit(url).path):
            return False
        return not (self.url_filter and self.url_filter.blocked(url))

    def sitemap_pages(self, site: Site, wanted: int, rng: random.Random) -> list[str]:
        listed = [absolute(f"{site.base}/", u) for u in site.robots.site_maps() or []]
        queue = [u for u in listed if u] or [f"{site.base}/sitemap.xml"]
        pages, used = [], 0
        while queue and used < MAX_SITEMAP_FILES and len(pages) < wanted:
            self.stop_if_over()
            url = queue.pop(0)
            used += 1
            try:
                _, _, body = self.fetch(site, url, MAX_SITEMAP_BYTES)
                children, locs = sitemap_links(gunzip(body, MAX_SITEMAP_BYTES))
            except Skip as e:
                self.count(f"sitemap_{e.reason}")
                continue
            rng.shuffle(children)
            queue += children
            pages += locs
        rng.shuffle(pages)  # 사이트맵 앞부분에 몰리지 않게 섞는다
        return pages[:wanted]

    def discover(self, site: Site, feeds: list[str]) -> list[tuple[str, str]]:
        found_feed = False
        rng = random.Random(xxhash.xxh64_intdigest(site.host.encode()))
        candidates: list[tuple[str, str]] = []
        for url in dict.fromkeys(feeds + [site.base + p for p in FEED_PATHS]):
            if found_feed and url not in feeds:
                break
            self.stop_if_over()
            try:
                _, _, body = self.fetch(site, url, MAX_FEED_BYTES)
            except Skip as e:
                if e.reason == "rate_limited":
                    raise
                continue
            links = feed_links(body, url)
            if links:
                found_feed = True
                candidates += [(u, "rss") for u in links]
        self.count("hosts_with_feed" if found_feed else "hosts_without_feed")
        wanted = self.opt.max_per_host * 5
        candidates += [(u, "sitemap") for u in self.sitemap_pages(site, wanted, rng)]
        return candidates

    def crawl_host(self, host: str, depth: int, scheme: str) -> tuple[list[dict], set[str], str]:
        pages, cross, status = [], set(), "done"

        def add_links(links: list[str]):
            for u in links:
                if len(cross) >= MAX_CROSS_LINKS:
                    return
                h = host_key(u)
                if h and h != host and h not in cross and domain_of(h) not in SKIP_DOMAINS and self.usable(u):
                    cross.add(h)

        try:
            if self.url_filter and self.url_filter.blocked(f"http://{host}/"):
                raise Skip("blocked_host")
            site = self.open_site(host, scheme)
            final, _, body = self.fetch(site, f"{site.base}/", MAX_HTML_BYTES)
            content = decode_html(body) or ""
            feeds, links = parse_html(content, final)
            if is_korean(content):
                add_links(links)
            candidates = self.discover(site, feeds)
            seen, foreign = set(), 0
            for url, via in candidates:
                if len(pages) >= self.opt.max_per_host:
                    break
                if time.time() > self.deadline:
                    status = "budget"
                    break
                url = urldefrag(url).url
                if host_key(url) != host:
                    add_links([url])
                    continue
                key = xxhash.xxh64_intdigest(url.encode("utf-8", "surrogatepass"))
                if key in seen or not self.usable(url) or self.is_known(url):
                    continue
                seen.add(key)
                if not self.reserve():
                    status = "budget"
                    break
                stored = False
                try:
                    final, ctype, body = self.fetch(site, url, MAX_HTML_BYTES)
                    if ctype and "html" not in ctype:
                        raise Skip("not_html")
                    content = decode_html(body) or ""
                    if not is_korean(content):
                        raise Skip("not_korean")
                    pages.append({"url": final, "html": body, "fetch_time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                  "host": host, "depth": depth, "via": via})
                    stored = True
                    add_links(parse_html(content, final)[1])
                except Skip as e:
                    self.count(f"page_{e.reason}")
                    foreign += e.reason == "not_korean"
                    if e.reason == "rate_limited" or (foreign >= MAX_FOREIGN_FIRST and not pages):
                        status = "rate_limited" if e.reason == "rate_limited" else "mostly_foreign"
                        break
                finally:
                    self.settle(stored)
        except Skip as e:
            status = e.reason
            if e.target and host_key(e.target):
                cross.add(host_key(e.target))
        except Exception as e:  # 사이트 하나의 이상한 응답 때문에 전체 수집이 멈추지 않게 한다
            status = f"error_{type(e).__name__}"
        self.count(f"host_{status}")
        return pages, cross, status

    def is_known(self, url: str) -> bool:
        if self.known is None:
            return False
        from sources.urlnorm import url_hash

        i = np.searchsorted(self.known, np.uint64(url_hash(url)))
        return bool(i < len(self.known) and self.known[i] == url_hash(url))

    def flush(self):
        if self.buffer:
            index = 1 + max((int(p.stem) for p in self.root.glob("[0-9]*.parquet")), default=0)
            path = self.root / f"{index:06d}.parquet"
            tmp = path.with_suffix(".tmp")
            pq.write_table(pa.Table.from_pylist(self.buffer), tmp, compression="zstd")
            tmp.rename(path)
        self.db.executemany("UPDATE hosts SET status=? WHERE host=?", self.finished)
        self.db.commit()
        self.buffer, self.finished, self.buffer_bytes = [], [], 0

    def next_host(self):
        row = self.db.execute("SELECT host, depth, seed FROM hosts WHERE status='pending' ORDER BY depth, rowid LIMIT 1").fetchone()
        if row:
            self.db.execute("UPDATE hosts SET status='running' WHERE host=?", (row[0],))
        return row

    def run(self) -> dict:
        t0 = time.time()
        last = t0
        self.deadline = t0 + self.opt.seconds
        with ThreadPoolExecutor(self.opt.threads) as pool:
            running = {}
            while True:
                while not self.is_over() and len(running) < self.opt.threads:
                    row = self.next_host()
                    if row is None:
                        break
                    running[pool.submit(self.crawl_host, row[0], row[1], row[2])] = row
                if not running:
                    break
                done, _ = wait(running, timeout=30, return_when=FIRST_COMPLETED)
                for f in done:
                    host, depth, _ = running.pop(f)
                    pages, cross, status = f.result()
                    self.buffer += pages
                    self.buffer_bytes += sum(len(p["html"]) for p in pages)
                    self.finished.append(("pending" if status == "paused" else status, host))
                    if depth < self.opt.depth:
                        self.db.executemany("INSERT OR IGNORE INTO hosts VALUES (?, ?, 'pending', 'https')", [(h, depth + 1) for h in sorted(cross)])
                if len(self.buffer) >= FLUSH_PAGES or self.buffer_bytes >= FLUSH_BYTES or len(self.finished) >= FLUSH_HOSTS:
                    self.flush()
                if time.time() - last > 60:
                    last = time.time()
                    self.progress(t0)
        self.flush()
        return self.progress(t0)

    def progress(self, t0: float) -> dict:
        counts = dict(self.db.execute("SELECT status, count(*) FROM hosts GROUP BY status").fetchall())
        summary = {"pages": self.saved, "hosts": counts, "details": dict(sorted(self.stats.items())), "seconds": round(time.time() - t0)}
        (self.root / "crawl_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"수집 {self.saved:,}쪽, 사이트 {counts}, {summary['seconds']}s", flush=True)
        return summary
