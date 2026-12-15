"""PDF에서 추출한 텍스트를 FineWeb-2와 비슷한 형식으로 정리 (입구 3).

FinePDFs 표본의 잡음을 세어 정한 규칙이다 (README "PDF"). 원문을 새로 쓰지 않고 줄과 공백만 다룬다.
  1. 표: 숫자 위주 표는 지우고, 글자 위주 표는 FineWeb-2의 |a||b| 형식으로 바꾼다
  2. 페이지 잡음: 여러 쪽에 반복되는 줄, 쪽 번호, 단위 표시만 있는 줄을 지운다
  3. 마크다운 흔적: 구분선, 코드 울타리, 제목 기호, 굵게 표시를 지운다
  4. 문단: 빈 줄을 없애 줄바꿈 하나로 맞춘다
  5. 띄어쓰기: 줄바꿈 때문에 끊긴 흔적이 있는 문서만, 한글 사이의 잘못된 공백을 Kiwi로 찾아 지운다 (공백 추가는 하지 않음)
"""

import re
from collections import Counter

from kiwipiepy import Kiwi

NUMERIC_CELL = re.compile(r"^[\s\d,.%()\-–—+~△▲▼/:원천억만백주개명회년월일]*$")
TABLE_SEP = re.compile(r"^\|[\s:|-]+\|\s*$")
PAGE_NO = re.compile(r"^\s*(?:[-–—]?\s*\d{1,4}\s*[-–—]?|(?:page|p\.)\s*\d+(?:\s*(?:/|of)\s*\d+)?|\d+\s*(?:/|of)\s*\d+)\s*$", re.I)
UNIT_ONLY = re.compile(r"^\s*\(?\s*단위\s*[:：].{0,15}\)?\s*$")
RULE_LINE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,}|`{3,}\w*)\s*$")
HEADING = re.compile(r"^#{1,6}\s+")
BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
BROKEN_END = re.compile(r"[가-힣] (?:다|니다|습니다|였다|했다|한다|이다|요)[.,?!]")
HANGUL = re.compile(r"[가-힣]")
MAX_SPACING_CHARS = 300_000

_kiwi = None


def _table_rows(block: list[str]) -> list[str]:
    """표 한 덩어리를 FineWeb-2 형식의 줄로 바꾼다. 숫자 위주면 빈 목록."""
    rows = [[c.strip() for c in s.strip().strip("|").split("|")] for s in block if not TABLE_SEP.match(s)]
    cells = [c for r in rows for c in r if c]
    if not cells or sum(bool(NUMERIC_CELL.match(c)) for c in cells) / len(cells) >= 0.5:
        return []
    return ["|" + "||".join(r) + "|" for r in rows]


def convert_tables(lines: list[str]) -> list[str]:
    out, block = [], []
    for s in lines + [""]:
        if s.lstrip().startswith("|"):
            block.append(s)
            continue
        if block:
            out += _table_rows(block)
            block = []
        out.append(s)
    return out[:-1]


def repeated_page_lines(text: str, page_ends: list[int] | None) -> set[str]:
    """숫자를 뺀 형태로 30% 이상의 쪽(최소 3쪽)에 나오는 짧은 줄."""
    if not page_ends or len(page_ends) < 3:
        return set()
    counts, start = Counter(), 0
    for end in page_ends:
        counts.update({_key(s) for s in text[start:end].splitlines() if 2 < len(s.strip()) < 80})
        start = end
    need = max(3, 0.3 * len(page_ends))
    return {k for k, v in counts.items() if v >= need}


def _key(line: str) -> str:
    return re.sub(r"\d+", "N", line.strip())


def repair_spacing(text: str) -> str:
    """Kiwi가 필요 없다고 본 공백 중 한글과 한글 사이의 것만 지운다."""
    global _kiwi
    if _kiwi is None:
        _kiwi = Kiwi()
    out = []
    for line in text.split("\n"):
        if not HANGUL.search(line):
            out.append(line)
            continue
        fixed = _kiwi.space(line, reset_whitespace=True)
        if fixed.replace(" ", "") != line.replace(" ", ""):  # 글자가 달라지면 적용하지 않음
            out.append(line)
            continue
        keep, k = set(), 0
        for c in fixed:
            if c == " ":
                keep.add(k)
            else:
                k += 1
        res, k = [], 0
        for i, c in enumerate(line):
            if c != " ":
                res.append(c)
                k += 1
            elif k in keep or not (0 < i < len(line) - 1 and HANGUL.match(line[i - 1]) and HANGUL.match(line[i + 1])):
                res.append(c)
        out.append("".join(res))
    return "\n".join(out)


def refine_row(row: dict, refiner) -> tuple[dict | None, dict | None]:
    """FinePDFs 한 행을 정제해 (통과 행, 제외 행) 중 하나를 돌려준다."""
    text = clean_pdf_text(row["text"], row["page_ends"])
    res = refiner.refine(text, row["url"]) if text.strip() else None
    reason = res.reason if res else "empty_after_clean"
    if reason:
        return None, {"id": row["id"], "url": row["url"], "dump": row["dump"], "extractor": row["extractor"], "reason": reason}
    lang, script = res.language.split("_")
    return {"text": res.text, "id": row["id"], "dump": row["dump"], "url": row["url"], "extractor": row["extractor"],
            "language": lang, "language_score": res.language_score, "language_script": script,
            "is_truncated": row["is_truncated"]}, None


def clean_pdf_text(text: str, page_ends: list[int] | None = None) -> str:
    repeated = repeated_page_lines(text, page_ends)
    lines = convert_tables(text.split("\n"))
    kept = []
    for s in lines:
        if not s.strip():
            continue
        if _key(s) in repeated or PAGE_NO.match(s) or UNIT_ONLY.match(s) or RULE_LINE.match(s):
            continue
        kept.append(BOLD.sub(r"\1", HEADING.sub("", s)).strip())
    out = "\n".join(kept)
    if len(BROKEN_END.findall(out)) >= 2 and len(out) <= MAX_SPACING_CHARS:
        out = repair_spacing(out)
    return out
