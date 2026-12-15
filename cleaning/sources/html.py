"""HTML에서 본문 추출. Common Crawl과 웹 수집이 함께 쓴다.

FineWeb-2와 같게 UTF-8을 먼저 시도하고, trafilatura를 favor_precision으로 호출한다.
UTF-8이 아닐 때 FineWeb-2는 cchardet로 인코딩을 찾지만, 여기서는 trafilatura가 함께 설치하는 charset_normalizer를 쓴다.
"""

from charset_normalizer import from_bytes
from trafilatura import extract


def decode_html(content: bytes) -> str | None:
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        best = from_bytes(content).best()
        return str(best) if best else None


def extract_text(html: str) -> str | None:
    return extract(html, favor_precision=True, include_comments=False, deduplicate=True)
