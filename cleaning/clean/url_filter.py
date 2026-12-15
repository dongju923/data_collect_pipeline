"""FineWeb-2의 URL 차단 필터 (datatrove 0.10.1에서 옮김, Apache-2.0, LICENSE.datatrove).

성인·스팸 도메인 목록과 금지어 목록(assets/url_filter/, datatrove에 포함된 파일)으로 URL을 거른다.
.bin은 tar.gz 파일로, Kaggle이 업로드 때 압축을 풀지 않도록 이름만 바꿨다.
"""

import re
import tarfile
from pathlib import Path

from tldextract import TLDExtract

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "url_filter"
NORMALIZER = re.compile(r"[^a-zA-Z0-9]+")
SOFT_WORD_THRESHOLD = 2


def _normalize(text: str) -> str:
    return NORMALIZER.sub("", text).lower()


def _lines(lines, normalize: bool = True) -> set[str]:
    return {_normalize(x) if normalize else x.strip() for x in lines if x and x[0] != "#"}


def _words(name: str) -> set[str]:
    return _lines((ASSETS / name).read_text(encoding="utf-8").splitlines(keepends=True))


class UrlFilter:
    def __init__(self):
        with tarfile.open(ASSETS / "url_blacklists_v0_3_0.bin", "r:gz") as tar:
            read = lambda name: tar.extractfile(name).read().decode("utf-8", errors="ignore").splitlines(keepends=True)
            names = {Path(m.name).name: m.name for m in tar.getmembers() if m.isfile()}
            self.domains = _lines(read(names["domains"]), normalize=False)
            self.urls = _lines(read(names["urls"]), normalize=False)
        self.banned = _words("banned_words.txt")
        self.soft = _words("soft_banned_words.txt")
        self.subwords = _words("banned_subwords.txt")
        self.extract = TLDExtract()

    def blocked(self, url: str) -> str | None:
        """차단 사유 또는 None."""
        info = self.extract(url)
        if info.registered_domain in self.domains:
            return "domain"
        if info.fqdn in self.domains:
            return "subdomain"
        if url in self.urls:
            return "url"
        words = set(NORMALIZER.split(url))
        if words & self.banned:
            return "hard_blacklisted"
        if len(words & self.soft) >= SOFT_WORD_THRESHOLD:
            return "soft_blacklisted"
        normalized = _normalize(url)
        if any(w in normalized for w in self.subwords):
            return "blacklisted_subword"
        return None
