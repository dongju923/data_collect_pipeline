"""FineWeb-2의 규칙 필터 (datatrove 0.10.1에서 옮김, Apache-2.0, LICENSE.datatrove).

Gopher 반복, FineWeb 품질, Gopher 품질 필터를 FineWeb-2 파이프라인과 같은 순서·설정으로 적용한다.
기준값은 configs/kor_Hang.yml(FineWeb-2의 한국어 설정)이고, 파이프라인에서 고정한 값은 코드에 적었다.
단어 분리도 FineWeb-2처럼 Kiwi로 하며, 필터마다 다시 토큰화하지 않고 문서당 한 번만 한다.
"""

import re
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from kiwipiepy import Kiwi

from .punctuation import PUNCTUATION_SET, TERMINAL_PUNCTUATION

KOR_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "kor_Hang.yml"
STOP_CHARS = tuple(TERMINAL_PUNCTUATION)
LONG_NUMBER = re.compile("[0-9,]{20,}")
MAX_CHARS = 400_000  # 한국어는 대략 글자 수의 절반이 단어 수라, 이보다 길면 10만 단어를 넘는다


def find_duplicates(x: list[str]) -> tuple[int, int]:
    seen, n, chars = set(), 0, 0
    for e in x:
        if e in seen:
            n += 1
            chars += len(e)
        else:
            seen.add(e)
    return n, chars


def top_ngram_chars(words: list[str], n: int) -> int:
    grams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
    if not grams:
        return 0
    gram, count = Counter(grams).most_common(1)[0]
    return len(gram) * count


def repeated_ngram_chars(words: list[str], n: int) -> int:
    seen, chars, i = set(), 0, 0
    while i < len(words) - n + 1:
        gram = "".join(words[i : i + n])
        if gram in seen:
            chars += len(gram)
            i += n
        else:
            seen.add(gram)
            i += 1
    return chars


class Fw2Filter:
    """check(text)는 (통과 여부, 제외 사유)를 돌려준다. 사유 이름은 FineWeb-2의 filter_reason과 같다."""

    def __init__(self, config: Path = KOR_CONFIG):
        self.cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        self.stop_words = set(self.cfg["stopwords"])
        self.kiwi = Kiwi(model_type="sbg")

    def words(self, text: str) -> list[str]:
        # 원본과 같이, 긴 숫자를 지운 문자열로 분석하고 위치는 원문에서 자른다
        tokens = [text[t.start : t.end] for t in self.kiwi.tokenize(LONG_NUMBER.sub("", text))]
        return [t.strip() for t in tokens if t.strip()]

    def check(self, text: str) -> tuple[bool, str | None]:
        if not text:
            return False, "empty"
        if len(text) > MAX_CHARS:  # 토큰화 없이 gopher_long_doc(10만 단어 초과)로 본다
            return False, "gopher_long_doc"
        if reason := self.line_checks(text):  # 토큰화가 오래 걸리므로 줄만 보면 되는 검사를 먼저 한다
            return False, reason
        words = self.words(text)
        if not words:
            return False, "empty"
        for step in (self.repetition, self.fineweb_quality, self.gopher_quality):
            if reason := step(text, words):
                return False, reason
        return True, None

    def line_checks(self, text: str) -> str | None:
        """단어 분리 없이 판단할 수 있는 검사. 판정은 아래 필터와 같고 순서만 앞당긴다."""
        lines = re.split("\n+", text)
        if find_duplicates(lines)[0] / len(lines) > self.cfg["dup_line_frac"]:
            return "dup_line_frac"
        lines = [s for s in text.split("\n") if s.strip()]
        if not lines:
            return "empty"
        if sum(s.endswith(STOP_CHARS) for s in lines) / len(lines) < self.cfg["line_punct_thr"]:
            return "line_punct_ratio"
        if find_duplicates(lines)[1] / len(text.replace("\n", "")) > 0.1:
            return "char_dup_ratio"
        return None

    def repetition(self, text: str, words: list[str]) -> str | None:
        """Gopher 반복 (FineWeb-2는 문단 중복과 줄 글자 중복을 끔)"""
        cfg = self.cfg
        lines = re.split("\n+", text)
        if find_duplicates(lines)[0] / len(lines) > cfg["dup_line_frac"]:
            return "dup_line_frac"
        for n, frac in cfg["top_n_grams"]:
            if top_ngram_chars(words, n) / len(text) > frac:
                return f"top_{n}_gram"
        for n, frac in cfg["dup_n_grams"]:
            if repeated_ngram_chars(words, n) / len(text) > frac:
                return f"duplicated_{n}_n_grams"
        return None

    def fineweb_quality(self, text: str, words: list[str]) -> str | None:
        """FineWeb 품질 (FineWeb-2는 짧은 줄 비율을 끄고 글자 중복을 0.1로 완화함)"""
        lines = [s for s in text.split("\n") if s.strip()]
        if not lines:
            return "empty"
        if sum(s.endswith(STOP_CHARS) for s in lines) / len(lines) < self.cfg["line_punct_thr"]:
            return "line_punct_ratio"
        if find_duplicates(lines)[1] / len(text.replace("\n", "")) > 0.1:
            return "char_dup_ratio"
        if text.count("\n") / len(words) > self.cfg["new_line_ratio"]:
            return "list_ratio"
        return None

    def gopher_quality(self, text: str, words: list[str]) -> str | None:
        cfg = self.cfg
        real = [w for w in words if any(c not in PUNCTUATION_SET for c in w)]
        if len(real) < 50:
            return "gopher_short_doc"
        if len(real) > 100_000:
            return "gopher_long_doc"
        avg = np.mean([len(w) for w in real])
        if avg < cfg["min_avg_word_length"]:
            return "gopher_below_avg_threshold"
        if avg > cfg["max_avg_word_length"]:
            return "gopher_above_avg_threshold"
        if text.count("#") / len(words) > 0.1:
            return "gopher_too_many_hashes"
        if (text.count("...") + text.count("…")) / len(words) > 0.1:
            return "gopher_too_many_ellipsis"
        lines = text.splitlines()
        if sum(s.lstrip().startswith(("•", "-")) for s in lines) / len(lines) > 0.9:
            return "gopher_too_many_bullets"
        if sum(s.rstrip().endswith(("...", "…")) for s in lines) / len(lines) > 0.3:
            return "gopher_too_many_end_ellipsis"
        if sum(any(c.isalpha() for c in w) for w in words) / len(words) < cfg["max_non_alpha_words_ratio"]:
            return "gopher_below_alpha_threshold"
        if len(self.stop_words.intersection(words)) < 2:
            return "gopher_enough_stop_words"
        return None
