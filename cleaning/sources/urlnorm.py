"""URL 정규화.

FineWeb-2 URL 제외, CC 스냅샷 간 중복 제거, 국내 플랫폼 수집기의 방문 기록이
모두 이 모듈을 써야 한다. 규칙이 다르면 같은 페이지가 다른 URL로 취급된다.

정규화 결과는 스킴을 뺀 `host[:port]/path[?query]` 형태다.
"""

import re
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit

import xxhash

TRACKING_PARAMS = {
    "fbclid", "gclid", "dclid", "msclkid", "yclid", "igshid",
    "_ga", "_gl", "mc_cid", "mc_eid",
    # 네이버 블로그 유입 경로 표시
    "trackingcode", "from",
}
TRACKING_PREFIXES = ("utm_",)

_PATH_SAFE = "/:@!$&'()*+,;=-._~"
_NAVER_BLOG_HOSTS = {"blog.naver.com", "m.blog.naver.com"}
_NAVER_POST_PATH = re.compile(r"^/([A-Za-z0-9_-]+)/(\d+)$")
_NAVER_POSTVIEW_PATH = re.compile(r"^/postview\.(naver|nhn)$", re.IGNORECASE)
_NAVER_BLOG_ROOT = re.compile(r"^/([A-Za-z0-9_-]+)$")


def _is_tracking(key: str) -> bool:
    k = key.lower()
    return k in TRACKING_PARAMS or k.startswith(TRACKING_PREFIXES)


def _normalize_naver_blog(path: str, params: list[tuple[str, str]]) -> str | None:
    """네이버 블로그 글 URL을 `blog.naver.com/{blogId}/{logNo}`로 통일. 글 URL이 아니면 None."""
    m = _NAVER_POST_PATH.match(path)
    if m:
        return f"blog.naver.com/{m.group(1)}/{m.group(2)}"
    q = {k.lower(): v for k, v in params}
    log_no = q.get("logno", "")
    if not log_no.isdigit():
        return None
    if _NAVER_POSTVIEW_PATH.match(path) and q.get("blogid"):
        return f"blog.naver.com/{q['blogid']}/{log_no}"
    m = _NAVER_BLOG_ROOT.match(path)
    if m:  # /{blogId}?Redirect=Log&logNo=N
        return f"blog.naver.com/{m.group(1)}/{log_no}"
    return None


def normalize_url(url: str) -> str:
    raw = url.strip()
    if "://" not in raw:
        raw = "http://" + raw
    try:
        parts = urlsplit(raw)
        host = (parts.hostname or "").rstrip(".")
        port = parts.port
    except ValueError:
        return url.strip().lower()

    if host.startswith("www."):
        host = host[4:]
    netloc = host if port in (None, 80, 443) else f"{host}:{port}"

    path = quote(unquote(parts.path), safe=_PATH_SAFE) or "/"
    if len(path) > 1:
        path = path.rstrip("/") or "/"

    params = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not _is_tracking(k)]

    if host in _NAVER_BLOG_HOSTS:
        post = _normalize_naver_blog(path, params)
        if post:
            return post
        netloc = "blog.naver.com"
    elif host.endswith(".tistory.com"):
        if path == "/m":
            path = "/"
        elif path.startswith("/m/"):
            path = path[2:]

    query = urlencode(sorted(params), quote_via=quote)
    return f"{netloc}{path}?{query}" if query else f"{netloc}{path}"


def url_hash(url: str) -> int:
    """정규화된 URL의 xxh64 (부호 없는 64비트 정수)."""
    return xxhash.xxh64_intdigest(normalize_url(url).encode("utf-8", "surrogatepass"))
