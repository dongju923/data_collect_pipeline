"""run.py의 정제 프로세스에서 돌아가는 작업. Refiner는 프로세스마다 하나를 쓴다."""

import signal

from clean import LANGUAGE, Refiner
from sources.pdf import refine_row

MAX_HTML_BYTES = 5_000_000

_refiner = None
_timeout = 0.0


def init_worker(extract_timeout: float = 1.0):
    global _refiner, _timeout
    _timeout = extract_timeout
    if _refiner is None:
        _refiner = Refiner()


def pdf_work(row: dict):
    return refine_row(row, _refiner)


def _alarm(signum, frame):
    raise TimeoutError


def _extract_with_limit(html: str):
    """FineWeb-2처럼 문서당 추출 시간을 제한한다. SIGALRM이 없는 Windows에서는 제한 없이 돈다."""
    from sources.html import extract_text

    if not hasattr(signal, "setitimer") or not _timeout:
        return extract_text(html)
    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, _timeout)
    try:
        return extract_text(html)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def url_work(page: dict):
    """직접 받은 페이지 하나를 Common Crawl과 같은 순서로 정제한다."""
    import uuid

    from sources.html import decode_html

    def reject(reason, lang=None, score=None):
        return None, {"url": page["url"], "reason": reason, "host": page["host"], "fetch_time": page["fetch_time"], "language": lang, "language_score": score}

    why = _refiner.url_filter.blocked(page["url"])
    if why:
        return reject(f"url_{why}")
    html = decode_html(page["html"])
    try:
        text = _extract_with_limit(html) if html else None
    except TimeoutError:
        return reject("extract_timeout")
    if not text:
        return reject("no_text")
    r = _refiner.refine(text)
    if r.reason:
        return reject(r.reason, r.language, r.language_score)
    lang, script = LANGUAGE.split("_")
    return {"text": r.text, "id": str(uuid.uuid5(uuid.NAMESPACE_URL, page["url"])), "dump": "urls", "url": page["url"], "date": page["fetch_time"],
            "file_path": None, "language": lang, "language_score": r.language_score, "language_script": script, "host": page["host"], "via": page["via"]}, None


def cc_work(page: dict):
    """Common Crawl 페이지 하나를 받아 (통과 행, 제외 행) 중 하나를 돌려준다."""
    from sources.common_crawl import fetch_record
    from sources.html import decode_html

    def reject(reason, lang=None, score=None):
        return None, {"url": page["url"], "reason": reason, "dump": page["dump"], "filename": page["filename"],
                      "offset": int(page["offset"]), "length": int(page["length"]), "language": lang, "language_score": score}

    why = _refiner.url_filter.blocked(page["url"])
    if why:
        return reject(f"url_{why}")
    try:
        got = fetch_record(page)
    except Exception as e:
        return reject(f"fetch_error:{type(e).__name__}")
    if got is None:
        return reject("no_response")
    if len(got["body"]) > MAX_HTML_BYTES:
        return reject("too_large")
    html = decode_html(got["body"])
    try:
        text = _extract_with_limit(html) if html else None
    except TimeoutError:
        return reject("extract_timeout")
    if not text:
        return reject("no_text")
    r = _refiner.refine(text)
    if r.reason:
        return reject(r.reason, r.language, r.language_score)
    lang, script = LANGUAGE.split("_")
    return {"text": r.text, "id": got["id"], "dump": page["dump"], "url": page["url"], "date": got["date"],
            "file_path": f"s3://commoncrawl/{page['filename']}", "language": lang, "language_score": r.language_score,
            "language_script": script}, None
