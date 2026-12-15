# 한국어 고품질 데이터 수집 파이프라인

수집 → 정제 → 스코어링 → 중복 제거 순서로 한국어 LLM 사전학습 데이터를 만든다.

| 경로 | 단계 | 내용 |
|---|---|---|
| `run.py` | 실행 | 읽기 → 정제 → fastText 사전 필터 → 품질 분류기 → 저장 |
| `dedup.py` | 중복 제거 | `run.py` 결과를 합쳐 MinHash로 거의 같은 문서를 제거 |
| `cleaning/` | 수집·정제 | 소스별 입구(FineWeb-2, FinePDFs, Common Crawl, 외부 URL), FineWeb-2 필터, 언어 판별, URL 정규화(`sources/urlnorm.py`, `--exclude-from`의 URL 비교) |

## 실행

```
python run.py --source fineweb2 --files 000_00000 --limit 10000 --out results/fineweb2
python run.py --source finepdfs --unit-size 50 --random-units 40 --out results/finepdfs
python run.py --source commoncrawl --dump CC-MAIN-2026-43 --index-files 3 --limit 2000 --exclude-from results/fineweb2 --out results/cc
python run.py --source urls --seeds results/cc --max-pages 2000 --exclude-from results/cc --out results/urls
python run.py --source parquet --input my_docs.parquet --out results/my_docs
```

| 옵션 | 뜻 |
|---|---|
| `--files`, `--limit`, `--random-units` | 처리 범위. 아무것도 안 주면 전체 (FineWeb-2 약 6,087만 건, FinePDFs 약 109만 건) |
| `--dump`, `--index-files` | Common Crawl 스냅샷과 읽을 색인 파일 수 (스냅샷당 300개, 무작위 선택) |
| `--exclude-from` | 이전 실행 결과에 있는 URL을 Common Crawl, 외부 URL 수집에서 뺌. 안 주면 빼지 않음 |
| `--seeds` | 외부 URL 수집의 시작 사이트. URL, 줄마다 URL이 적힌 파일, `url` 열이 있는 parquet, `run.py` 결과 폴더 |
| `--max-pages`, `--max-per-host` | 외부 URL 수집의 전체 쪽 수 (기본 2,000)와 사이트당 쪽 수 (기본 100) |
| `--crawl-depth` | 외부 링크를 따라갈 단계 수 (기본 2, 0이면 시작 사이트만) |
| `--crawl-only` | 글만 받고 정제와 채점은 하지 않음. 나중에 같은 `--out`으로 이 옵션 없이 실행하면 이어서 처리 |
| `--crawl-delay`, `--crawl-threads`, `--crawl-seconds`, `--user-agent` | 도메인당 요청 간격(기본 2초), 동시 처리 사이트 수(기본 16), 수집 시간 제한(기본 1시간), 요청에 쓸 이름 |
| `--workers` | 정제 프로세스 수. 기본은 CPU 코어와 여유 메모리에 맞춰 자동 |
| `--gpus` | 채점에 쓸 GPU 수. 기본은 전부 (GPU마다 프로세스를 나눠 띄움) |
| `--extract-timeout` | 문서당 본문 추출 제한 시간 (Linux만) |
| `--shuffle`, `--resume` | 구간 순서 섞기, 이전 결과 폴더의 끝난 구간 건너뛰기 |
| `--unit-size` | 한 번에 읽는 문서 수 (기본 2,000) |
| `--prefilter` | fastText value가 이 값 미만이면 분류기를 건너뜀 (기본: FinePDFs 0.5, 그 밖 1.0) |
| `--no-prefilter`, `--no-score` | fastText 끄기, 분류기 끄기 |
| `--keep-text` | FineWeb-2 결과에 본문 포함 (다른 소스는 항상 포함) |
| `--shard i/n`, `--max-seconds` | 여러 컴퓨터·노트북에 나눠 돌리기, 시간 제한 |
| `--tokens-per-batch` | A.X 모델의 배치당 토큰 수. 기본은 GPU 메모리에 맞춰 자동 (12GB 미만 16,384, 24GB 미만 32,768, 그 이상 65,536) |
| `--chunks-per-batch` | 이전 klue 조각 모델(`--model dongju923/ko-document-quality-classifier`)의 배치 크기 |

결과는 `<out>/kept/*.parquet`이고 `fasttext_value`, `pred_expr`, `pred_value`, `bucket`(top, mid, bottom) 열이 붙는다. `bucket`은 value 기준이다. top은 3.3 이상이고, mid 하한은 FinePDFs 2.5, 그 밖의 소스(`--source parquet` 포함)는 2.75다. fastText에서 걸러진 문서는 `pred_value`가 비어 있고 `bucket`이 bottom이다. 정제에서 제외된 문서는 `<out>/rejected/`. 끝난 구간은 건너뛰므로 다시 실행하면 이어서 한다.

FinePDFs에서는 선별에 value와 `bucket`만 쓰기를 권한다.

Common Crawl은 색인 파일별 페이지 목록을 `<out>/pages/<dump>/`에 저장한다. `--index-files`를 늘려 같은 폴더로 다시 실행하면 끝난 구간은 건너뛰고 새 파일만 추가로 처리한다. FineWeb-2를 함께 쓰면 `--exclude-from`에 그 결과 폴더를 지정해 겹치는 URL을 건너뛴다.

외부 URL 수집(`--source urls`)은 시작 사이트마다 `robots.txt`를 읽고, RSS·Atom과 사이트맵에서 글 주소를 얻어 HTML을 받는다. 한국어 글의 외부 링크는 다음 단계의 사이트가 되고, 글자 중 한글이 30% 미만인 페이지의 링크는 따라가지 않는다. 받은 HTML은 `<out>/pages/urls/`에 저장하고, 그 뒤는 Common Crawl과 같은 정제와 채점을 거친다.

- `robots.txt`가 금지한 주소는 받지 않고, 같은 도메인에는 요청 간격과 사이트의 `Crawl-delay`를 지킨다. 429나 503을 받으면 그 사이트를 그만둔다. 로그인이나 접근 제한은 우회하지 않는다.
- 사설망 주소와 FineWeb-2 URL 차단 목록의 사이트는 받지 않는다.
- 같은 폴더로 다시 실행하면 끝나지 않은 사이트부터 잇는다. 끝난 사이트는 `--max-per-host`를 늘려도 다시 받지 않는다.
- 사이트별 결과와 건너뛴 이유는 `<out>/pages/urls/crawl_stats.json`에 있다.

## 중복 제거

```
python dedup.py --input results/fineweb2 results/finepdfs results/cc --out results/dedup
```

`--input`에 `run.py` 결과 폴더를 여러 개 준다. FineWeb-2를 포함하려면 `run.py`를 `--keep-text`로 실행해야 한다. 기본으로 `bucket`이 top, mid인 문서만 비교하고 저장하며, `--buckets`로 바꿀 수 있다.

서명은 FineWeb-2가 쓴 datatrove의 MinHash와 같다 (단어 5개 조각, 해시 14묶음 x 8개). 그룹마다 `pred_value`가 가장 높은 문서를 남기고, 같으면 더 긴 문서를 남긴다. 결과는 `<out>/kept/*.parquet`(`dup_group`, `dup_group_size` 열 추가), `<out>/removed/*.parquet`, `<out>/summary.json`이다. 서명은 `<out>/sigs/`에 저장되어 다시 실행하면 새 파일만 계산한다.

숫자를 0으로 바꿔 비교하므로 연도만 다른 보고서나 틀이 같은 짧은 페이지도 묶일 수 있다. 내용은 같고 표현이 다른 문서를 찾는 SemDedup은 아직 없다.

## 모델

- 품질 분류기: Hugging Face `dongju923/ko-document-quality-classifier-ax` (A.X Encoder 통째 입력, 웹 + PDF 라벨, 현재 private, `hf auth login` 필요). Ampere 이상 GPU에 `flash-attn`이 있으면 Flash Attention 2로 2배 이상 빠르다. 이전 klue 모델은 `--model dongju923/ko-document-quality-classifier`
- fastText 사전 필터: 같은 저장소의 `fasttext_value.bin`을 받는다 (`--fasttext-model`로 로컬 파일 지정 가능)
- 언어 판별: `cis-lmu/glotlid` `model_v3.bin` (FinePDFs 정제에 필요, 처음 쓸 때 자동으로 받음)

환경은 `requirements.txt` (conda `data_collect`, Python 3.10).

FinePDFs는 CPU 정제가 병목이라 GPU를 늘려도 처리량이 크게 늘지 않는다 (Kaggle CPU 4개 기준 10시간에 원문 약 3만 건).
