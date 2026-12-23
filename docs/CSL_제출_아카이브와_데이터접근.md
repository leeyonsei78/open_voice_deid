# CSL 투고용 `runs/` 아카이브안과 데이터 접근

- 작성: 2026-12-23 (KST), 브랜치 `paper/csl-submission`
- 목적: *Computer Speech & Language* 원고(`paper/csl/manuscript.md`)의 Data availability와
  재현성 아티팩트(M4)를 위해, `runs/` 원시 산출물 중 **무엇을 공개하고 무엇을 제외하는지**를 정한다.
- 현재 상태: `runs/`는 `.gitignore` 대상이라 저장소에 없다. 원본은 집 PC `C:\work\open_voice_deid\runs\`
  에만 있으므로 아카이브 생성(M4)은 집 PC에서 실행했다.
- **M4 실행 결과(2026-12-23, 집 PC)**: `dist\open_voice_deid_eval_v1.zip` 생성(47파일, run 5개
  `main_cpu_rule_v1`·`main_cpu_llm_v1`·`zeroth_s2_a090`·`zeroth_s2_a080`·`zeroth_s2_a070`),
  SHA-256 `a6fb1cd8b386933869eff7a48e79e3ff973c95e4f576be69abac41660fb77b48`. 압축 해제 후
  `voicedeid.verify --run-dir dist\archive_check\main_cpu_rule_v1 --json` → `ok: true`,
  `errors: []`, `warnings: []`, `records: 432`; `recompute_metrics.py` →
  `재계산 일치: metrics.csv, comparisons.csv`. 만들 때 `zeroth_s2_a090/a080/a070`의 `analysis.md`
  미존재 경고 3건이 있었고(본실행 E1 분석 대상은 main run 2개이며 이들 run에는 경고가 없어
  `analysis.md`가 포함된 것으로 확인), **Zenodo/OSF 업로드와 DOI 발급은 아직 하지 않았다.**

## 1. 공개 범위 (run별)

| 파일 | 공개 여부 | 이유 |
|---|---|---|
| `manifest.json` | 공개 | protocol_hash·code_hash·git·모델 digest·환경·산출물 sha256. `config_path`에 `C:\work\...` 작업 경로가 들어가지만 사용자명·이메일은 없음(생성 스크립트가 검사). |
| `config_resolved.json` | 공개 | 실제 실행 설정(alpha override 포함) |
| `metrics.csv` | 공개 | 조건별 지표·CI |
| `comparisons.csv` | 공개 | 주 비교·탐색적 비교(Holm 포함) — M2의 원천 |
| `report.md` | 공개 | run 자동 보고서 |
| `analysis.md` | 공개(있으면) | M1 `make_analysis_report.py` 산출물(D1/D2·E1) |
| `raw.jsonl` | 공개 | 대화×조건 원시 기록(누출 판정·원인·전사문). **원음 없음** |
| `embeddings.jsonl` | 공개 | `recompute_metrics.py` 독립 재계산에 필요(수치 벡터) |
| `llm_calls.jsonl` | 있으면 공개 | LLM 호출 통계(216회) |
| `*.wav`, `data/`, `cache/`, 모델 가중치 | **제외** | 원음·TTS 캐시·모델 파일은 재배포하지 않는다 |

- 합성 main run(`main_cpu_rule_v1`, `main_cpu_llm_v1`)의 `raw.jsonl`에는 100% 허구 대본과
  합성 음성의 전사문만 있다.
- Zeroth run(`zeroth_s2_a090/a080/a070`, M3의 `a060/a097`)의 `raw.jsonl`·`embeddings.jsonl`에는
  **공개 데이터셋 Zeroth-Korean(OpenSLR 40, CC BY 4.0) 발화의 ASR 가설과 임베딩**이 들어간다.
  원음은 넣지 않고, 아카이브 `README.md`·`DATA_LICENSE.md`에 출처와 라이선스를 표기한다.

## 2. 아카이브 생성 (M4)

```powershell
Set-Location C:\work\open_voice_deid
git checkout paper/csl-submission
git pull origin paper/csl-submission
.venv\Scripts\python.exe scripts\make_archive.py `
  --out dist\open_voice_deid_eval_v1.zip `
  --runs main_cpu_rule_v1 main_cpu_llm_v1 zeroth_s2_a090 zeroth_s2_a080 zeroth_s2_a070
```

- M3 결과가 있으면 `--runs` 끝에 `zeroth_s2_a060 zeroth_s2_a097`를 추가한다.
- `--no-raw` / `--no-embeddings`로 제외 가능. 기본값은 둘 다 포함(재계산 가능성 우선).
- 스크립트는 표준 라이브러리만 쓰며, 다음을 만든다:
  - `dist\open_voice_deid_eval_v1.zip` — run별 산출물 + `README.md`, `LICENSE`,
    `DATA_LICENSE.md`, `SHA256SUMS.txt`, `archive_manifest.json`
  - `dist\open_voice_deid_eval_v1.zip.sha256` — zip의 SHA-256
- 텍스트 산출물에서 `C:\Users\...`, `/home/...`, 이메일 주소 패턴이 보이면 경고를 출력한다.
  경고가 있으면 내용을 검토한 뒤 `--strict`로 재실행해 차단할 수 있다.
- zip 타임스탬프는 고정(2026-12-23 00:00:00)이라 같은 입력이면 같은 zip이 나온다(결정적).

### 압축 해제 후 검증

```powershell
Expand-Archive dist\open_voice_deid_eval_v1.zip -DestinationPath dist\archive_check -Force
.venv\Scripts\python.exe -m voicedeid.verify --run-dir dist\archive_check\main_cpu_rule_v1 --json
.venv\Scripts\python.exe scripts\recompute_metrics.py --run-dir dist\archive_check\main_cpu_rule_v1
```

`verify`의 `code_hash` 비교는 현재 체크아웃의 `voicedeid\*.py` 기준이다. 이 브랜치는 문서·스크립트만
추가하므로(패키지 코드 무변경) main-protocol-v1 시점과 같은 `code_hash`가 나온다.

## 3. 게재처와 DOI

- 권장: **Zenodo** (무료 DOI, 버전 관리) 또는 **OSF**. GitHub Release 첨부도 가능하지만 DOI는 없다.
- zip과 `.sha256`을 함께 올리고, DOI를 받으면 `paper/csl/manuscript.md`의 Data availability와
  `declarations.md`의 DOI placeholder(`*[pending deposit after M4]*`)를 교체한다.
  현재 원고에는 아카이브 파일명(47파일)·SHA-256·`verify ok: true`·`재계산 일치`까지 적혀 있고
  DOI 자리만 placeholder로 남아 있다.
- 아카이브 라이선스: 코드 MIT(`LICENSE`), 합성 데이터·평가 기록 CC BY 4.0(`DATA_LICENSE.md`, 제안).
  사용자가 확정하기 전에는 Zenodo 업로드하지 않는다.

## 4. 데이터 접근 요약 (원고 Data availability와 동일 내용)

1. 코드·설정·합성 생성기: https://github.com/leeyonsei78/open_voice_deid (브랜치 `paper/csl-submission`,
   태그 `main-protocol-v1` → 커밋 `8cb37a9f99d425b977bfa5b61e352c64c6501b5b`).
2. 합성 대화: `voicedeid/scripts_gen.py`를 seed `20261218`로 실행해 재생성.
3. Zeroth-Korean: https://openslr.org/40 (CC BY 4.0) — 원음은 재배포하지 않음.
4. 평가 기록 아카이브: `open_voice_deid_eval_v1.zip`(47파일), SHA-256
   `a6fb1cd8b386933869eff7a48e79e3ff973c95e4f576be69abac41660fb77b48`; 압축 해제 후 `verify ok: true`
   (432 records)·`재계산 일치` 확인. DOI는 Zenodo/OSF 업로드 후 기입.
5. 새로 수집한 음성·사람 참여자: 없음.
