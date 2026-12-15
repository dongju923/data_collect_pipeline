"""소스 간 문서 형식 비교 지표. 정제 결과가 FineWeb-2에 얼마나 가까운지 볼 때 쓴다."""

import re

import numpy as np

SENT_END = re.compile(r"[.?!。다요]\s*$")


def format_stats(docs: list[str]) -> dict:
    lines = [[s for s in d.split("\n") if s.strip()] for d in docs]
    flat = [s for ls in lines for s in ls]
    return {"문서 수": len(docs), "길이 중앙값": float(np.median([len(d) for d in docs])),
            "1,000자당 줄 수": float(np.mean([len(ls) / max(1, len(d)) * 1000 for ls, d in zip(lines, docs)])),
            "줄 길이 중앙값": float(np.median([len(s) for s in flat])),
            "문장으로 끝나는 줄": float(np.mean([bool(SENT_END.search(s)) for s in flat])),
            "짧은 줄(<20자)": float(np.mean([len(s.strip()) < 20 for s in flat])),
            "표 줄 비율": float(np.mean([s.lstrip().startswith("|") for s in flat])),
            "빈 줄이 있는 문서": float(np.mean(["\n\n" in d for d in docs]))}
