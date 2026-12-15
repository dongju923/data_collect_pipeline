"""모든 소스가 공유하는 정제 단계. 소스별 입구(Common Crawl, 웹, PDF)는 이 모듈로 최종 형식을 맞춘다."""

from typing import NamedTuple

from .filters import Fw2Filter
from .formatters import final_touches

LANGUAGE = "kor_Hang"


class Result(NamedTuple):
    text: str | None  # 탈락이면 None
    reason: str | None  # 통과면 None
    language: str | None = None
    language_score: float | None = None


class Refiner:
    """FineWeb-2의 순서대로 URL 차단, 언어 판별, 규칙 필터, 다듬기를 적용한다 (중복 제거는 별도 단계)."""

    def __init__(self, check_url: bool = True, check_language: bool = True):
        self.filter = Fw2Filter()
        self.url_filter = None
        self.language = None
        if check_url:
            from .url_filter import UrlFilter

            self.url_filter = UrlFilter()
        if check_language:
            from .language import LanguageId

            self.language = LanguageId()

    def refine(self, text: str, url: str | None = None) -> Result:
        if url and self.url_filter and (why := self.url_filter.blocked(url)):
            return Result(None, f"url_{why}")
        lang, score = self.language.predict(text) if self.language else (None, None)
        if self.language:
            if lang != LANGUAGE:
                return Result(None, "language", lang, score)
            if score < self.filter.cfg["language_score"]:
                return Result(None, "language_score", lang, score)
        ok, reason = self.filter.check(text)
        return Result(final_touches(text), None, lang, score) if ok else Result(None, reason, lang, score)
