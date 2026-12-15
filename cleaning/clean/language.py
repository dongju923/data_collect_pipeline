"""문서 언어 판별. FineWeb-2와 같은 GlotLID v3 모델을 쓴다.

모델(약 1.7GB)은 cache/models/에 두며, 없으면 처음 쓸 때 내려받는다. fastText는 Windows에서 한글 경로를 못 여므로 폴더로 이동해 상대 경로로 연다.
"""

import os
from pathlib import Path

import fasttext

MODEL = Path(os.environ.get("GLOTLID_MODEL", Path(__file__).resolve().parents[1] / "cache" / "models" / "model_v3.bin"))


class LanguageId:
    def __init__(self, path: Path = MODEL):
        if not path.exists():  # 없으면 Hugging Face에서 받는다
            from huggingface_hub import hf_hub_download

            path.parent.mkdir(parents=True, exist_ok=True)
            hf_hub_download("cis-lmu/glotlid", path.name, local_dir=str(path.parent))
        cwd = os.getcwd()
        os.chdir(path.parent)
        try:
            self.model = fasttext.load_model(path.name)
        finally:
            os.chdir(cwd)

    def predict(self, text: str) -> tuple[str, float]:
        """(언어_문자, 확률). 예: ("kor_Hang", 0.99)"""
        prob, label = self.model.f.predict(text.replace("\n", " ") + "\n", 1, 0.0, "strict")[0]
        return label.replace("__label__", ""), float(prob)
