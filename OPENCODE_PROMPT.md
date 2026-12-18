# OPENCODE_PROMPT — voicedeid 실모델 파일럿 · 재현성 하드닝 · 본실험 확장

> **이 문서를 받은 OpenCode 에이전트는 아래 지시를 Step 1 → Step 4 순서대로 끝까지 수행한다.**
> 사용자는 이 파일을 OpenCode 대화창에 그대로 붙여넣거나 `OPENCODE_PROMPT.md를 읽고 지시대로 실행해줘`라고 요청한다.
> 작업 위치: 이 파일이 있는 저장소 루트(`pyproject.toml`, `voicedeid/`, `configs/`가 있는 폴더, git root). 명령은 Windows PowerShell 기준이다.
> 기준 커밋: `37723ae` (2026-12-18, **지금은 여기서 `git pull origin main` 후 시작한다**).

---

## 0. 공통 원칙 — 모든 단계에서 위반 금지

1. **시작 절차**: `git status` 가 깨끗한지 확인 → `git pull origin main` → `git log --oneline -5` 로 현재 HEAD 확인. HEAD 가 `37723ae` 또는 그 이후가 아니거나 작업 트리가 dirty 면 **멈추고 보고**한다(임의로 stash/reset 하지 않는다).
2. **먼저 읽을 파일**: `README.md`, `docs/프로토타입_노트.md`, `configs/smoke.yaml`, `configs/pilot_local_pc.yaml`, `configs/smoke_edge_tiny.yaml`, `voicedeid/` 전체(`schema.py`, `scripts_gen.py`, `ko_text.py`, `tts.py`, `asr.py`, `detect.py`, `redact.py`, `vc.py`, `conditions.py`, `metrics.py`, `manifest.py`, `run_experiment.py`), `tests/` 전체. 코드를 고치기 전에 기존 계약(함수 경계, dataclass 필드, CLI)을 파악한다.
3. **내부망 반출 금지 (불변)**:
   - 실제 보험 상담 음성·전사문·임베딩·회사 내부망 자료는 **이 작업에 절대 넣지 않는다.** 집 PC·저장소·외부 서비스 어디로도 내보내지 않는다.
   - 이 저장소는 **공개·합성·동의 낭독 음성만** 사용한다: 자체 가상 대본(100% 허구, seed 결정적), `edge-tts` 합성음(공개·합성 자료에만), 공개 데이터셋(Zeroth-Korean, CC BY 4.0).
   - 새 데이터·모델을 쓰기 전에 라이선스와 출처를 확인해 `docs/프로토타입_노트.md` 표와 `manifest.json` 에 기록한다.
4. **법령 용어 (불변)**: 4분류 이름은 `PERSONAL_INFO`(개인정보) · `UNIQUE_ID`(고유식별정보) · `CREDIT_INFO`(개인신용정보) · `MEDICAL`(병력정보)만 쓴다. **'민감정보'라는 표현을 코드·라벨·문서·리포트·주석·커밋 메시지에 쓰지 않는다**(「개인정보 보호법」 제23조의 법적 용어라 이 프로젝트의 분류명으로 부적절). 필요하면 '비식별 대상 정보/대상 구간/대상 항목'으로 표현한다.
5. **표현 규칙**: 이 처리는 익명화를 보장하지 않는다 → 문서·보고에서 **'재식별 위험 감소'** 로 쓴다. mock 수치를 실제 성능처럼 쓰지 않는다. 확인하지 못한 것은 "확인되지 않음"으로 적는다(추정으로 채우지 않는다).
6. **라이선스**: VoicePrivacy 2026 저장소(GPL-3.0)·Seed-VC(GPL-3.0) 코드를 복사하지 않는다. 공개 모델/알고리즘과 MIT·Apache-2.0 가중치만 쓴다(WavLM-large 는 HF 카드 라이선스 미표기 → 쓰기 전에 원 저장소 라이선스 확인, 불명확하면 쓰지 않고 사유 기록). 모델 라이선스·가중치 해시를 `model_info()` 와 `docs/프로토타입_노트.md` 에 남긴다.
7. **저장소 위생**: `cache/`, `data/`, `.venv/`, `*.wav`, 모델 가중치·원음 음성 파일은 커밋하지 않는다(`.gitignore` 확인·보강). 비밀값·계정 정보·절대 로컬 경로(사용자명 등)를 커밋하지 않는다.
8. **테스트·커밋**: 새 기능마다 `tests/` 에 pytest 추가. 단계(또는 기능)마다 커밋하고, 커밋 전 `python -m pytest` **전체 통과**(기준 69 passed → 신규 테스트만큼 증가)를 확인한다. 커밋 메시지는 한국어로 무엇을·왜 바꿨는지. `main` 브랜치에 커밋 → `git push origin main` (원격 `https://github.com/leeyonsei78/open_voice_deid.git`). 단계가 끝날 때마다 §5 보고 양식으로 짧게 보고하고 다음 단계로 넘어간다.
9. **실행 순서**: Step 1 → Step 2 → Step 3(우선순위 3-1 → 3-2 → 3-3 → 3-4 → 3-5) → (여유 있으면 3-6) → 최종 보고. 오래 걸리는 실행(실모델 파일럿·본실험)은 시작 전에 예상 시간을 알리고 진행한다. 환경 제약(Ollama 미설치, GPU 없음, 네트워크 차단)으로 못 하는 항목은 건너뛰고 **사유와 대안**을 보고에 적는다.

---

## 1. 현재 구현 상태 (커밋 `37723ae` 기준 — 확인된 사실)

**패키지**: `voicedeid` v0.1.0, Python ≥3.12, 프로젝트 임시명 `voice-deid-pilot`. 코어 의존성 `numpy·scipy·PyYAML`(+`pytest`), 무거운 모델은 lazy import.

**폴더 지도**

| 경로 | 역할 |
|---|---|
| `voicedeid/schema.py` | dataclass·`Category`(4분류)·`PRESET_CONDITIONS`(9개 프리셋)·JSON 직렬화 |
| `voicedeid/scripts_gen.py` | 보험 상담 가상 대본 생성기(100% 허구, seed 결정적, train/test 템플릿·화자 분리). 화자 2명(상담사·고객), 상담유형 5종 |
| `voicedeid/ko_text.py` | 숫자 수사 정규화(공일공→010), 금액 파서(`12만 3천 원`·`삼백오십만 원`→원 단위 정수), 편집거리 |
| `voicedeid/tts.py` | 합성음: `mock`(글자별 25ms 톤 코덱, 실제 음성 아님) / `edge_tts`(한국어 보이스 3종: `ko-KR-SunHiNeural`(F), `ko-KR-InJoonNeural`·`ko-KR-HyunsuMultilingualNeural`(M), 화자별 rate ±4%/pitch ±8Hz 미세 변형, WordBoundary→글자 시각 정렬, mp3→16k WAV 는 ffmpeg) |
| `voicedeid/asr.py` | `mock`(톤 해독+오류 모의) / `faster_whisper`(word_timestamps, language=ko, vad_filter). pipeline(small)과 eval(large-v3)을 별도 모델로 분리 |
| `voicedeid/detect.py` | `DeidTargetDetector`: 규칙(번호류·주소·금액·이름 문맥)+사전(병력·신용·개인정보)+약한 용어+선택적 `OllamaDetector`(기본 비활성) |
| `voicedeid/redact.py` | 구간 제거(`silence`/`beep`/`substitute`), 병합, 길이 정규화(`normalize_lengths`) |
| `voicedeid/vc.py` | `NoAnonymizer`, `McAdamsAnonymizer`(LPC 워핑, 발화별 alpha 지터), `MockVcAnonymizer`, `KnnVcAdapter`/`FreeVcAdapter`(자리만, `NotImplementedError`) |
| `voicedeid/conditions.py` | `Services` + `run_condition` — `step_vc/step_asr/step_detect/step_redact` 경계. A/B/C/D1/D2/S(+LN) 실행기 |
| `voicedeid/metrics.py` | L1(전면/부분)·R1·E1·O1·U1·U2·S1(EER·임베딩·trials·`fit_lda_projection`), 클러스터 부트스트랩 CI, Holm |
| `voicedeid/manifest.py` | `RunManifest`, `protocol_hash`, `code_hash`, `git_info`, `environment_info`, `collect_model_infos`, `verify_model_weights` |
| `voicedeid/run_experiment.py` | CLI → `raw.jsonl`·`metrics.csv`·`comparisons.csv`·`config_resolved.json`·`manifest.json`·`report.md` |
| `configs/smoke.yaml` · `smoke_edge_tiny.yaml` · `pilot_local_pc.yaml` | mock smoke / 소량 실경로 / 집 PC 실모델 파일럿 |
| `tests/` | pytest **69개** (현재 전부 통과) |
| `docs/프로토타입_노트.md` | 설계 결정·법령 매핑·라이선스·한계·다음 단계 |
| `runs/smoke_20261218_224542/` · `smoke_20261218_224659/` | mock smoke 2회 산출물 |

**조건(짝지은 비교)**
- `schema.PRESET_CONDITIONS` 에는 9개: `A`(원본) · `B`(VC만) · `C`(제거만) · `D1`(제거→VC) · `D2`(VC→**변환된 오디오에서 다시 ASR·탐지**→제거) · `S`(오라클 제거) · `D1_LN` · `D2_LN` · `S_LN`(번호·금액 구간을 균일 길이로).
- 현재 `smoke.yaml`·`pilot_local_pc.yaml` 의 `conditions` 는 **8개**: `[A, B, C, D1, D2, S, D1_LN, S_LN]` — **`D2_LN` 은 프리셋에만 있고 설정에는 아직 없다**(Step 3-5 에서 추가).

**4분류와 숫자 비식별**
- `PERSONAL_INFO`(개인정보: name·phone·address·workplace·family·rare_event·rare_event_open) — 개인정보 보호법 제2조
- `UNIQUE_ID`(고유식별정보: rrn) — 개인정보 보호법 시행령 제19조
- `CREDIT_INFO`(개인신용정보: card·account·**premium**·**payout**·amount·loan·card_debt·delinquency·credit_rating·income·repayment·interest) — 신용정보법 제2조 제1호의3다목
- `MEDICAL`(병력정보: disease·surgery·medication·test) — 개인정보 보호법 제23조·신용정보법 제33조 제2항
- 숫자형과 한국어 수사형 모두 탐지: `010-1234-5678`/`공일공에 일이삼사오육칠팔`, `120,000원`/`십이만 원`, `350만원`/`삼백오십만 원`, `12만 3천 원`.
- 금액 문맥 트리거: `보험료`·`납입`→`premium`(0.97), `보험금`·`해지환급금`·`환급금`·`청구액`·`수령액`·`지급액`·`보장금액`→`payout`(0.97), `월급`·`연봉`·`소득`·`급여`·`수입`·`대출`·`연체`·`갚`→`amount`(0.95), 트리거 없으면 단독 `amount`(0.72).
- **부분 누출**: 번호·금액류(`NUMBER_SUBTYPES = phone, rrn, card, account, amount, premium, payout`)는 일부 자리만 복원돼도 `partial` 로 센다(숫자열 최장공통부분열 ≥ max(3, 30%) 또는 짧은 값은 ≥ max(2, 40%), 금액은 원 단위 파서 일치=전면, 아니면 숫자열 부분 누출).

**지표·통계**
- L1 잔존 누출률(주, 평가용 ASR `asr.eval`로 재전사), S1 화자 EER(주, ignorant / lazy_informed / semi_informed), R1 탐지 재현율, E1 누출 원인(asr_error / detection_miss / time_alignment_error / other), O1 과잉 제거율, U1 CER, U2 상담유형 분류 정확도.
- 불확실성: 화자(클러스터) 단위 부트스트랩 95% CI, 주 비교 2개(`L1_D1_vs_B`, `S1_D1_vs_C`)에만 Holm 보정, `D1 vs D2` 비교는 탐색적.
- `semi_informed`(프로토타입): train split 익명화 임베딩에 LDA 선형 투영을 적합한 축소판(VPC 2026의 ECAPA+WavLM 융합 파인튜닝 공격자가 아님).

**검증된 것 (mock smoke, 2026-12-18)**
- 커밋 `af4e66e` 에서 smoke 1회(`runs/smoke_20261218_224542`, 12 train + 12 test 대화 × 8조건, 실패 0), 이어 같은 `protocol_hash`·`code_hash` 로 재실행(`runs/smoke_20261218_224659`) → `metrics.csv` sha256 `b538282fe04b1ad1ee5a502cf9ac78b84f564669db3e464c7befc9ce746a5e9b`, `comparisons.csv` sha256 `447eb4f118ca97d30003b200c8849413432c2eda3edce9abaf40f3a4915b26ca` **동일**. (`metrics.csv`·`comparisons.csv` 파일 바이트가 두 실행에서 같음.)
- `smoke.yaml` protocol_hash `8b31ff7709e7194d8116a1a499409655c9cb9a8e6f1f73c971fdd246fafae72a`, 현재 code_hash `6ea25d34d48c8ef63b13b34bcde1eae4031fd069a209262e09decf14a27ee21c`.
- ⚠️ smoke 수치는 mock 신호·오류 모의 기반 파이프라인 기능 검증용이며 **실제 음성·실제 모델 성능이 아니다**. report 의 수치를 논문에 쓰지 않는다.

**아직 없는 것 (이 프롬프트에서 채운다)**
- `manifest.models[*].weights_sha256` 이 전부 `null` (실제 가중치 해시 미기록), `manifest.environment` 에 pip freeze·torch·CUDA·GPU·ffmpeg 없음.
- `python -m voicedeid.verify` 없음, `scripts/` 폴더 없음(독립 재계산 스크립트 없음), 실행 산출물 해시(`artifacts`) 미기록.
- S1 재계산용 임베딩이 run 폴더에 저장되지 않음(`run_experiment.py` 메모리의 `embs` 만 존재).
- `KnnVcAdapter`/`FreeVcAdapter` 미구현, Zeroth-Korean 어댑터 없음, Ollama 탐지기 실호출·테스트 없음.
- 실모델 파일럿(`pilot_local_pc.yaml`) 완주 확인 안 됨(샌드박스에서 edge-tts 한국어 3보이스 합성·tiny/base 전사만 소량 확인).

---

## 2. Step 1 — 집 PC 환경 점검 및 실모델 파일럿 (`pilot_local_pc.yaml`)

### 1-1. 환경 점검

```powershell
# 저장소 루트에서
py -3.12 -m venv .venv            # 없을 때만
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
pip install edge-tts faster-whisper speechbrain torch
# ffmpeg 가 PATH 에 있는지(없으면 edge-tts mp3→wav 변환이 실패)
ffmpeg -version
# GPU/CUDA
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-cuda')"
python --version; git --version
```

- 확인 결과를 `docs/환경점검_집PC.md` 에 남긴다(OS, CPU, RAM, GPU/VRAM, CUDA, Python, torch, faster-whisper, speechbrain, edge-tts, ffmpeg 버전과 날짜). **계정명·전화번호 같은 개인정보는 적지 않는다.**
- 이전 작업 기록상 집 PC GPU는 6GB VRAM 급(RTX 3050 계열)으로 알려져 있으나 **반드시 `nvidia-smi` 로 직접 확인**한다. `pilot_local_pc.yaml` 은 `asr.eval.model: large-v3`, `compute_type: int8`, `device: auto`다.
  - VRAM 이 부족해 OOM 이 나면: `device: cpu` 로 timeline 확인하거나 eval 모델을 `medium` 으로 낮춘 **별도 설정 파일**(`configs/pilot_local_pc_gpu.yaml` 등)을 만들어 실행하고, 바뀐 값과 사유를 보고·manifest 에 남긴다(원본 `pilot_local_pc.yaml` 은 함부로 덮지 않는다. 설정이 바뀌면 `protocol_hash` 도 바뀐다).
  - CPU만 있으면 `device: cpu`, `compute_type: int8` 유지. 예상 소요 시간을 먼저 보고한다.

### 1-2. 기존 테스트 확인

```powershell
python -m pytest
```

- **69 passed** 확인(실패·skip 없음). 소요 시간을 기록한다. 환경 때문에 실패하면 원인을 고친 뒤 진행한다.

### 1-3. 실모델 소량 파일럿

```powershell
python -m voicedeid.run_experiment --config configs/pilot_local_pc.yaml --limit 6 --run-id pilot_limit6_<YYYYMMDD_HHMMSS>
```

- 첫 실행은 edge-tts 합성(캐시 생성) · faster-whisper small·large-v3 가중치 다운로드(HF) · SpeechBrain ECAPA(`speechbrain/spkrec-ecapa-voxceleb`) 다운로드로 시간이 걸린다. 진행 로그를 그대로 보여준다.
- 실패 시 `runs/pilot_limit6_*/manifest.json` 의 `failures`(traceback 포함)를 읽고 원인을 해결한다: ffmpeg 없음, 모델명·캐시 경로, 네트워크/프록시, 메모리 부족, edge-tts 보이스 오류 등. `max_retries: 1` 로 재시도 기록이 남는다.
- **완료 후 `runs/pilot_limit6_*/report.md`·`manifest.json`·`raw.jsonl` 을 읽고 아래 3가지를 측정해 기록한다**(보고 + `docs/파일럿_기록.md` 신규, 커밋):
  1. **한국어 단어 타임스탬프 정확도**: 파이프라인 ASR(`small`) 단어 타임스탬프 vs 정답 구간(`gold.time_start/time_end`). `raw.jsonl` 의 `detection_spans[].raw_time_start/raw_time_end` 와 정답을 비교하거나, 작은 스크립트 `scripts/timestamp_audit.py` 를 추가해 gold 항목별 시작·끝 오차의 평균/중앙값/95분위/±0.5s 초과 비율을 낸다(테스트 1개 동반, 권장).
  2. **ASR 오류 양상**: pipeline ASR 전사문 vs 원문 대본(같은 seed 로 `generate_split` 재생성 가능)에서 치환·삭제·삽입 사례 20~30건을 범주별(숫자/금액/병명/이름/일반어)로 정리. 특히 수사형 숫자(`공일공에…`, `삼백오십만 원`)·숫자형 금액(`120,000원`, `350만원`)을 Whisper 가 숫자/한글로 어떻게 전사하는지, `premium`/`payout` 트리거 문맥이 전사 후에도 유지되는지 기록. 평가용 `large-v3` 와 `small` 의 차이도 한 줄.
  3. **1건당 소요 시간**: `raw.jsonl` 의 `timings_s`(`condition`, `eval_asr`) 합계와 `manifest.notes` 의 `elapsed_s` 로 (대화 1건 × 조건 1개)당 평균 초, (대화 1건 × 8조건)당 평균 초, 본실험(train 30 + test 24 = 54 대화 × 8~9조건) 예상 시간(시간 단위)을 계산.
- report 의 핵심 수치(L1, 전면/부분, R1, O1, U1, U2, S1 EER, E1 분해, 실패 수)를 표로 정리. **한계를 함께 적는다**: `--limit 6` 은 test 6·train 6 대화라 CI 가 넓고 S1 화자 수가 적어 불안정, edge-tts 보이스 3종 한계.
- 커밋: `pilot: 집 PC 실모델 파일럿(--limit 6) 결과와 환경 점검` (`docs/환경점검_집PC.md`, `docs/파일럿_기록.md`, `runs/pilot_limit6_*/`, 필요 시 `scripts/timestamp_audit.py`+테스트) → push.

---

## 3. Step 2 — 재현성 하드닝 패스 (반드시 코드로 구현 + 테스트)

Step 1 결과와 무관하게 코드로 구현하고 pytest 로 검증한다. 아래 2-1 ~ 2-5 를 각각 커밋(2~4개 커밋으로 묶어도 좋다)하고, 마지막에 smoke 재실행으로 verify·recompute 통과를 확인한다.

### 2-1. 모델 가중치 해시·리비전·버전 기록 (`manifest.py`, `asr.py`, `tts.py`, `metrics.py`)

현재 `manifest.models` 의 `weights_sha256` 이 모두 `null` 이다. 실제 값으로 채운다.

- **faster-whisper**: 로드된 모델의 로컬 캐시에서 CTranslate2 `model.bin` 의 sha256, HF 스냅샷 커밋 해시(`snapshots/<commit>`), `config.json` 의 `model_size`/`quantization` 등 요약. 캐시 경로: Hugging Face Hub 캐시(`%USERPROFILE%\.cache\huggingface\hub\models--Systran--faster-whisper-<model>\snapshots\<commit>\...` — `SystemRoot` 환경변수가 아니라 `Path.home()` 기준; `download_root` 설정 시 그 아래). 실제 로드 경로를 객체에서 얻을 수 있으면 우선 사용하고 아니면 hub 캐시 탐색. **가중치 sha256 은 파일이 크므로 `(path, size, mtime_ns)` 키로 결과를 디스크 캐시**(예: `cache/sha256_cache.json`, gitignore 대상 `cache/` 아래)해 재실행 때 재계산을 피한다. 파일이 없으면 `null` + `note`.
- **speechbrain ECAPA**: `embedding.savedir`(기본 `cache/ecapa`) 안의 가중치 파일(`embedding_model.ckpt` 등) sha256, `hyperparams.yaml` 에서 읽을 수 있으면 모델 revision/출처. 파일 없으면 `null`.
- **edge-tts**: 합성 WAV 캐시(`cache/tts/*.npy`+`*.json`) 전체의 **결정적 집계 해시**를 기록: 정렬된 `(파일명, sha256)` 목록의 canonical JSON sha256 → `weights_sha256`(또는 `tts_cache_sha256`), 그리고 합성에 쓴 **voice 집합**(`ko-KR-SunHiNeural`, `ko-KR-InJoonNeural`, `ko-KR-HyunsuMultilingualNeural` 등 실제 사용 목록), rate/pitch 규칙, `edge-tts` 패키지 버전, 캐시 파일 수. 캐시가 비면 `null`.
- **mock / spectral / mcadams / rule detector** 같은 비학습 백엔드는 `weights_sha256: null` 유지 + `note: "학습 가중치 없는 결정적 규칙/DSP"`.
- 구현 위치: `manifest.py` 에 예를 들어 `enrich_model_infos(models: dict, root: Path, cfg: dict) -> dict` 를 추가하고 `run_experiment.py` 에서 `collect_model_infos(...)` 뒤에 호출. `verify_model_weights`(이미 있음)를 활용해도 된다.
- **테스트** (`tests/test_manifest.py` 확장 또는 `tests/test_model_hash.py`): 임시 디렉터리에 가짜 가중치 파일 → sha256 일치, 캐시 히트(파일 안 지워도 두 번째 호출이 캐시 사용), 파일 누락 시 `null`, edge-tts 캐시 집계 해시가 파일 순서·mtime 에 무관하게 결정적.

### 2-2. 환경 메타데이터 확장 (`manifest.py: environment_info`)

`manifest.environment` 에 아래를 추가한다. **어떤 항목이 없어도 예외로 중단하지 않고 `null`/빈 값으로 기록**한다.

- `pip_freeze`: 전체 설치 패키지 `이름==버전` 정렬 목록(`importlib.metadata.distributions()` 로 구현 권장, `pip freeze` 서브프로세스도 가능).
- `torch`: `version`, `cuda_available`, `cuda_version`(`torch.version.cuda`), `cudnn`, `gpu_names`(`torch.cuda.get_device_name(i)` 목록, 없으면 `[]`), `gpu_total_memory_mb`(가능하면). `torch` 미설치면 `{"installed": false}`.
- `os`: `platform.system()/release()/version()`, `cpu`: `platform.processor()`, `platform.machine()`, `os.cpu_count()`, 가능하면 CPU 모델 문자열(Windows 레지스트리/`wmic` 는 피하고 `platform.processor()` 로 충분, `psutil` 없으면 생략)과 전체 RAM(`os.sysconf` 없으면 Windows API 또는 생략).
- `ffmpeg`: `ffmpeg -version` 첫 줄(없으면 `null`).
- `packages`: `faster_whisper`, `speechbrain`, `edge_tts` 버전(설치 안 됐으면 `null`).
- 기존 키(`python`, `platform`, `machine`, `processor`, `numpy`, `scipy`, `voicedeid`)는 그대로 둔다(하위 호환).
- **테스트**: 키와 타입 검증, torch 미설치 환경에서도 죽지 않음(monkeypatch 로 import 실패 모의), pip_freeze 가 리스트이며 정렬됨.

### 2-3. 산출물 해시 + `python -m voicedeid.verify --run-dir <dir>` (`voicedeid/verify.py` 신규)

**(a) run_experiment 가 실행 산출물과 임베딩을 기록하게 한다.**
- run 디렉터리에 **`embeddings.jsonl`** (또는 `embeddings.npz`) 추가: 각 줄/배열에 `split`, `condition`, `dialogue_id`, `turn_id`, `speaker_id`, `dim`, float32 벡터(`embs` dict — `run_experiment.py` 의 `embs[split][cond.id]` 는 `(turn_id, speaker_id, vec)` 목록). S1(EER·semi-informed)을 `raw.jsonl` 만으로 재계산할 수 없으므로 **반드시 저장**한다. 양은 합성/공개 음성에서 나온 것이며 실제 상담 임베딩이 아니다.
- `manifest.json` 에 **`artifacts`** 항목 추가: `raw.jsonl`, `metrics.csv`, `comparisons.csv`, `config_resolved.json`, `report.md`, `embeddings.jsonl`(또는 `.npz`) 각각의 `{"sha256": ..., "bytes": ...}`. manifest 자신은 제외. 저장 순서(파일 쓰기 → 해시 계산 → manifest 저장)에 주의. `report.md` 를 manifest 에 넣으려면 report 를 먼저 쓴 뒤 해시를 계산하거나, report 를 manifest 저장 뒤에 쓰고 `artifacts` 는 report 제외로 명시한다(어느 쪽이든 verify 스펙과 일치하게).

**(b) `voicedeid/verify.py` + `python -m voicedeid.verify --run-dir <run> [--json] [--strict-code] [--allow-legacy]`**

검증 항목(하나라도 실패하면 **exit code 1**, 모두 통과하면 0, 사람이 읽는 요약 출력; `--json` 이면 결과 JSON):

- a) 필수 파일 존재: `manifest.json`, `config_resolved.json`, `raw.jsonl`, `metrics.csv`, `comparisons.csv`, `embeddings.*`(신규 run 만). 구버전 smoke run(`artifacts` 없음)은 `--allow-legacy` 없으면 "구버전 산출물: artifacts 항목 없음"으로 실패.
- b) `manifest.protocol_hash == protocol_hash(manifest.config)` 이고 `== protocol_hash(json.load(config_resolved.json))`. (`manifest.config_path` 는 실행한 PC 의 절대 경로라 존재 여부를 검사하지 않는다.)
- c) `manifest.artifacts` 의 각 파일 sha256·bytes 재계산 일치. `artifacts` 에 빠진 필수 파일이 있으면 실패.
- d) `manifest.code_hash` 가 64자 hex. 현재 체크아웃의 `code_hash()` 와 다르면 **경고**만(코드가 그 뒤 바뀔 수 있음), `--strict-code` 면 실패.
- e) `raw.jsonl` 스키마/무결성: 각 줄 JSON 파싱, 필수 키(`dialogue_id`, `condition`, `split`, `n_gold`, `leaks`, `e1_causes`, `error`, `retries`) 존재, `condition ∈ config.conditions`, `split ∈ {train,test}`, `leaks[].category ∈ {personal_info, unique_id, credit_info, medical}`, `leaks[].leak_type ∈ {none, full, partial}`, `leaks[].cause ∈ {null, asr_error, detection_miss, time_alignment_error, other}`, 줄 수 ≤ (n_train+n_test)×조건 수, `dialogue_id`·`condition` 중복 없음.
- f) `metrics.csv`: 헤더 == `run_experiment._METRIC_COLS`(순서까지), 행 수 == `len(config.conditions)`, `condition` 열 순서 일치, 숫자 파싱 가능(빈칸은 NaN 허용).
- g) `comparisons.csv`: 헤더 == `["id","metric","a","b","estimate_a","estimate_b","diff","ci_low","ci_high","p_raw","p_holm","note"]`, 조건에 `D1`·`B`·`C` 가 있으면 `L1_D1_vs_B`·`S1_D1_vs_C` 존재, `p_holm` 은 주 비교 2개에만 값이 있고 나머지는 빈칸.
- h) `embeddings.*`: 비어 있지 않음, `dim` 일관, `speaker_id`·`turn_id`·`condition` 이 `raw.jsonl` 의 같은 dialogue/split 과 정합(조건별 행 존재).
- verify 는 **run 산출물을 절대 수정하지 않는다**(읽기 전용).
- **테스트** (`tests/test_verify.py`): 작은 정상 run fixture(또는 `tmp_path` 에 최소 run 생성) → 통과(exit 0). 변조 케이스 각각 실패 검출: raw.jsonl 한 줄 수정(해시 불일치), metrics.csv 헤더 변경, category 오타, 누락 파일, protocol_hash 불일치, 잘못된 condition. CLI `main(["--run-dir", ...])` 반환 코드 검증.

**(c) smoke 재실행 확인**: `python -m voicedeid.run_experiment --config configs/smoke.yaml --run-id smoke_posthardening_<ts>` → `python -m voicedeid.verify --run-dir runs/smoke_posthardening_<ts>` → OK. 새 run 의 `metrics.csv`·`comparisons.csv` sha256 이 기존 smoke(`b53828…`, `447eb4…`)와 같은지도 확인해 기록한다(코드 변경이 계산 로직을 바꾸지 않았다는 증거; `code_hash` 는 달라짐).

### 2-4. 독립 재계산 스크립트 `scripts/recompute_metrics.py`

```powershell
python scripts/recompute_metrics.py --run-dir runs/<run_id> [--tolerance 1e-9] [--write]
```

- **`voicedeid` 패키지를 import 하지 않는 독립 구현** (표준 라이브러리 + numpy/scipy/csv 만). 입력: `raw.jsonl`, `config_resolved.json`, `embeddings.*`. 출력: `metrics.csv`·`comparisons.csv` 의 **모든 열**을 재계산해 원본과 비교.
- 재현해야 하는 계산(구현 전에 `voicedeid/metrics.py`·`run_experiment.py` 원문을 반드시 읽고 그 규칙을 그대로 따른다):
  - L1(전면/부분/CI), R1, O1(`sum(over_redaction_s)/sum(non_target_s)`), U1(`sum(cer_errors)/sum(cer_ref_len)`), U2(train 전사문 `eval_asr_text` 로 TF-IDF 중심 분류기 재적합 → test `u2_pred`·`u2_acc`; 기존 run 의 `u2_pred` 와 자체 계산 일치 확인), E1 비율(조건별 `e1_causes` 합산).
  - S1: `build_trials` 의 same/diff 쌍 구성(같은 화자: 서로 다른 발화 i≠j; 다른 화자: 결정적 부분 표집 `max_diff_pairs`, seed), `compute_eer`(임계값 스위프 선형보간), `bootstrap_eer_ci`, `paired_bootstrap_eer_diff`, `semi_informed`(train split 익명화 임베딩에 `fit_lda_projection` — 공분산·ridge·eigh 상위 `semi_max_dim` 차원 — 적합 후 시험 쌍 채점), ignorant/lazy_informed 모드.
  - 통계: `cluster_bootstrap_mean_ci`, `paired_cluster_bootstrap_diff`, `holm_adjust`. **난수 시드 규칙**(원문 확인 필수): run seed = S (설정 `seed`), `_summarize` 안 seed=0 → CI seed `0+7`, EER 부트스트랩 `S+17`, `L1_D1_vs_B` `S+31`, `S1_D1_vs_C` `S+47`, `L1_D1_vs_D2` `S+53`, `S1_D1_vs_D2` `S+59`, trials 표집 seed `S`(모드 무관). numpy `default_rng`(PCG64) 사용.
- 비교 출력: 열별 일치/불일치 표. 정수 열 완전 일치, 실수 열은 허용오차(기본 목표는 **문자열 완전 일치**; 반올림·부동소수 차이가 나면 `--tolerance` 로 수치 비교하고 차이 목록을 출력). 종료 코드: 일치 0, 불일치 1. `--write` 면 `runs/<id>/recomputed/{metrics,comparisons}.csv` 로 저장(**원본 덮어쓰기 금지**).
- **테스트** (`tests/test_recompute.py`): 작은 fixture(또는 기존 smoke run) 로 recompute 결과가 원본과 일치함을 검증. 불일치를 일부러 만든 fixture 로 exit 1 검증.
- 실행 결과(`smoke_20261218_224659` 또는 새 smoke run 대상)를 `docs/프로토타입_노트.md` 에 한 줄 반영.

### 2-5. 프로토콜 동결 체크 (`protocol_hash` + git tag)

- 최종 설정 파일 `configs/final.yaml` 을 만든다(Step 1 파일럿 결과로 여유 시간·제거 방법·표본 수를 정하기 전이면 `pilot_local_pc.yaml` 을 기반으로 `conditions` 에 `D2_LN` 을 넣은 초안 + 각 필드 선택 근거 주석).
- `python -m voicedeid.verify --freeze --config configs/final.yaml --tag protocol-v1` (verify.py 안에 구현; 서브커맨드가 복잡하면 `voicedeid/freeze.py` 로 분리해도 된다):
  - `protocol_hash(config)`, `code_hash()`, `git HEAD`, branch, dirty 출력.
  - `dirty=true` 면 동결을 거부하고 커밋을 먼저 하라고 안내.
  - 깨끗하면 annotated tag `protocol-v1` 생성: `git tag -a protocol-v1 -m "protocol_hash=<...> code_hash=<...> commit=<...>"`.
  - 사용자에게 `git push origin main --tags` 를 안내(작업 트리가 깨끗하면 자동 실행 가능).
- `python -m voicedeid.verify --run-dir <run> --expect-tag protocol-v1`: run 의 `manifest.protocol_hash` 가 tag 시점 커밋에서 계산한 `protocol_hash(config_at_tag)` 와 같고 `manifest.git.commit` 이 tag 커밋과 같은지 검증(다르면 실패, 이유 출력).
- 동결 절차·규칙(설정 변경 금지, tag 이동 금지, 변경 시 `protocol-v2`)을 `docs/프로토타입_노트.md` 에 기록.
- **테스트**: temp git repo 에서 freeze → tag 생성 → `--expect-tag` 통과/불일치 실패 검증(`git` 은 subprocess, 테스트 환경에 git 있음).
- 커밋 & push (`--tags` 포함).

---

## 4. Step 3 — 실모델 본실험 확장 (우선순위 순 — 각 항목 끝날 때마다 커밋·푸시·짧은 보고)

### 3-1. [1순위] Zeroth-Korean 어댑터 — 다화자 S1(화자 재식별) 평가 신뢰도 확보

**문제**: 현재 실모델 파일럿 합성음은 edge-tts 한국어 보이스 3종뿐(SunHi / InJoon / Hyunsu + rate±4%·pitch±8Hz 미세 변형)이라 S1(semi-informed EER)이 3종 화자에 묶여 재식별 평가 신뢰도가 낮다. 공개 다화자 데이터셋 **Zeroth-Korean**(OpenSLR 40 / HF `Bingsu/zeroth-korean`, **CC BY 4.0**, 16kHz 낭독체; 원 배포 105명·51.6h — HF/OpenSLR 판본과 goodatlas GitHub 판본 181명·95.7h 는 다를 수 있으니 **받은 판본의 화자 수·발화 수·매니페스트 버전을 manifest 에 기록**)으로 실제 화자 다수에 대한 S1을 측정한다.

- `scripts/download_zeroth_korean.py`: 공식 공개 URL에서 내려받아 `data/zeroth/` 에 저장(`.gitignore` 에 `data/` 추가). 출처 URL·라이선스(CC BY 4.0)·파일 체크섬·다운로드 날짜를 `data/zeroth/SOURCE.json`(또는 docs)에 기록. **원음 wav 는 절대 git 에 커밋하지 않는다.**
- `voicedeid/zeroth_adapter.py` (또는 `sources.py`): 로컬 `data/zeroth/` 에서 화자별 발화(wav, transcript, speaker_id)를 읽어 `Dialogue`(1 turn = 1 발화, `fictional=False`, `split`·`seed` 채움) 목록으로 변환. config: `data.source: zeroth_korean`, `data.zeroth_dir`, `data.n_speakers`(≥20), `data.n_enroll_utts`·`data.n_test_utts`(화자당 등록/시험 발화, 서로 다른 발화), `data.n_gold: 0`(Zeroth 원문은 gold 라벨 없음).
- `run_experiment.py` 에 데이터 소스 분기 추가: Zeroth 모드에서는 `generate_split` 대신 어댑터가 만든 대화 목록을 쓰고, gold 가 0개면 L1/R1/E1/O1/U1·E1 분해는 `n_gold=0`/NaN 으로 report 에 "해당 없음(gold 없음)"이라 명시. 조건 `A`(원본)·`B`/`D1`(VC 후) 등은 그대로 실행, **S1(EER — ignorant/lazy_informed/semi_informed)은 ECAPA 임베딩으로 반드시 계산**한다. `configs/zeroth_s1.yaml` 추가(tts.backend 는 사용하지 않음 표시, embedding ecapa, vc mcadams(또는 Step 3-2 의 VC), asr·탐지·redaction 은 gold 없음 모드에서 최소 동작/비활성임을 명시).
- 평가 기준: 화자 ≥20명(가능하면 30명 이상), train/test 화자 분리, 조건 A 대비 B/D1 의 ignorant·lazy-informed·semi-informed(+Step 3-3의 PLDA/적응 공격자) EER 표 + CI. `report.md` 와 분석에 반영.
- **테스트**: 작은 가짜 Zeroth 디렉터리 fixture(임시 wav 몇 개·가짜 transcript/meta) 로 파싱·화자 분리·split 분리·run 분기·S1 계산 테스트(네트워크 없이).
- 커밋: `feat(zeroth): Zeroth-Korean 다화자 S1 화자 재식별 어댑터 + 테스트` (+ 실행 결과 `runs/zeroth_s1_*/`). manifest 에 데이터 출처·라이선스·화자/발화 수 기록.

### 3-2. [2순위] 오픈소스 목소리 변환(VC) 백엔드 어댑터 — kNN-VC / FreeVC 등

- `voicedeid/vc.py` 의 `KnnVcAdapter`(kNN-VC, MIT, `bshall/knn-vc`) / `FreeVcAdapter`(FreeVC, MIT, `OlaWod/FreeVC`) 중 **최소 1개를 실제 구현**(lazy import). 나머지는 자리 유지·사유 기록.
- 원칙: 학습 없이 공개 사전학습 가중치만 사용. GPL 코드(VoicePrivacy 2026 저장소·Seed-VC) 복사 금지. WavLM-large 는 HF 카드 라이선스 미표기 → 사용 전 원 저장소 라이선스 확인해 docs 에 기록, 불명확하면 사용 보류 사유를 남긴다.
- 요구사항:
  - 가중치는 `cache/` 아래에 다운로드(gitignore), 다운로드 후 SHA-256 검증, `model_info()` 에 `id`·`revision`·`weights_sha256`·`license` 기록.
  - **길이 보존**: 출력 샘플레이트·길이가 입력과 다르면 리샘플/트림/패딩으로 원본 샘플 수와 정확히 일치시킨다(골드 시간 축 유지; 잘라내거나 채운 샘플 수를 `meta` 에 기록). 입출력 16k mono float32.
  - **결정성**: `rng`(조건별 시드)로 대상 화자(레퍼런스 풀의 임의 화자)를 선택 → 같은 입력·rng 면 같은 출력. `segment_bounds`(발화/구간 단위) 계약 유지.
  - 짧은 입력·무음 처리 정책 명시, 실패(모델 미설치, 네트워크 없음) 시 명확한 예외. 실패는 `manifest.failures` 에 기록.
  - 한국어 성능 보장 없음(영어 LibriSpeech/VCTK 학습) → 파일럿에서 한국어 품질(ASR 오류·탐지 영향)을 실측해 한계로 적는다.
- **테스트** (네트워크 없이): 더미/스텁 가중치 또는 합성 사인파로 (a) 길이 보존 (b) 유한값 (c) 결정성(같은 rng → 같은 배열) (d) `model_info` 키 (e) 미설치 시 에러 메시지. 실제 가중치 테스트는 환경변수/`@pytest.mark.slow` 옵트인.
- 실행: `configs/pilot_knnvc.yaml`(또는 `_freevc`) 추가해 `configs/pilot_local_pc.yaml` 의 `vc.backend` 만 바꾸고 `--limit` 소량 실행 → 동작·소요 시간·한국어 ASR 오류 양상 확인 후 커밋.
- 커밋: `feat(vc): kNN-VC(또는 FreeVC) VC 어댑터 + 길이 보존·결정성 테스트`.

### 3-3. [3순위] semi-informed 공격자 고도화

현 LDA 프로토타입(`fit_lda_projection`, `semi_informed`)은 비교용으로 **유지**하고, 화자 임베딩 기반 코사인/PLDA 및 변환 조건 적응 공격자를 추가한다.

- 임베딩(ECAPA 등)은 이미 코사인 점수(`build_trials`)로 평가된다. 추가:
  - **PLDA 백엔드** (순수 numpy/scipy 구현): LDA 차원축소 → within/between 공분산(또는 공분산 백색화) 기반 PLDA 점수. 학습은 train split 의 **익명화(같은 조건·같은 변환 도구로 만든)** 임베딩으로 한다.
  - **변환 조건 적응 공격자** 모드 추가(예: `semi_informed_plda` / `semi_informed_adapted`): train split 익명화 발화에 PLDA(또는 판별 투영+PLDA)를 적합 → test 시험을 그 공간에서 코사인/PLDA 로 채점. train·test 화자는 겹치지 않게(split 보장).
  - `scoring.s1_attack_modes` 에 새 모드를 추가할 수 있게 `run_experiment.py`·`metrics.py` 를 일반화(기존 `ignorant`, `lazy_informed`, `semi_informed` 동작 불변).
  - ECAPA 외 WavLM 특징 융합은 라이선스 확인 후에만(미확인 시 미구현 사유 명시).
- **정확한 한계 기술**: VPC 2026 공식 공격자는 ECAPA+WavLM-large 융합 모델을 9,000시간 음성변환 데이터로 사전학습 후 익명화 데이터로 파인튜닝한 것이고 공식 순위 지표는 semi-informed EER이다. 우리 구현은 그 축소·적응판이므로 "VPC 2026 점수와 직접 비교 불가"를 report·docs 에 명시한다.
- **테스트**: 합성 임베딩으로 PLDA 점수 방향성(같은 화자 점수 > 다른 화자), 투영 차원, 결정성, trial 쌍 구성, EER 경계(동일 분포 → 0.5 근처).
- 커밋.

### 3-4. [4순위] 탐지기 고도화 — 로컬 Ollama LLM + 한국어 문맥 결합 (4분류·숫자 부분 누출 유지)

- `detect.py` 의 `OllamaDetector`(기본 비활성, `detection.llm.enabled: false`)를 실제 호출·테스트 가능하게 다듬는다:
  - HTTP 호출을 주입 가능하게 분리(테스트용), 타임아웃·연결 실패·JSON 파싱 실패 시 **규칙 탐지 결과로 fallback** + 실패 기록을 `manifest.failures` 에 남김(또는 detector 반환 meta). 프롬프트의 4분류 라벨(`personal_info|unique_id|credit_info|medical`) 유지, 응답 항목은 전사문의 정확한 부분문자열만 매핑.
  - LLM 후보 + 규칙·사전 후보 **병합 규칙** 명시: 같은/겹치는 문자 스팬은 긴 스팬 우선(같은 길이면 높은 신뢰도), LLM 후보 confidence 0.7 유지, 결과 `DetectionSpan` 필드 기존 그대로(`method="ollama_llm"`).
  - **한국어 문맥 보강(LLM 없이도)**: 금액 트리거(`premium`: 보험료·납입 / `payout`: 보험금·해지환급금·환급금·청구액·수령액·지급액·보장금액 / `amount`: 월급·연봉·소득·급여·수입·대출·연체·갚), 숫자형·한국어 수사형 금액, 4분류와 `NUMBER_SUBTYPES` 부분 누출 판정은 **절대 깨지지 않게** 회귀 테스트로 고정. '민감정보' 표현 금지.
  - 집 PC 확인: `ollama list` 로 설치 모델 확인(qwen2.5:14b 등). 있으면 `configs/pilot_llm_detect.yaml` 로 `detection.llm.enabled: true` 소량(`--limit 6`) 실행 → 규칙 단독 대비 R1·L1 변화와 소요 시간을 기록. 없으면 규칙 단독 실행만 하고 "Ollama 미설치로 확인되지 않음"을 보고.
- **테스트**: 로컬 더미 HTTP 서버(`http.server` + `threading`)로 OllamaDetector 정상 응답 / 잘못된 JSON / 타임아웃 / 연결 실패, 후보 병합 규칙, 기존 숫자·보험료·보험금 탐지·부분 누출 회귀(기존 69개 포함 전체 통과).
- 커밋.

### 3-5. [5순위] D1 vs D2 순서 효과 + E1 누출 원인 분해 자동 리포트

- **조건 보강**: `configs/final.yaml` 의 `conditions` 에 `D2_LN` 을 포함해 9개 프리셋(`A,B,C,D1,D2,S,D1_LN,D2_LN,S_LN`)을 모두 비교한다(현재 smoke/pilot 은 `D2_LN` 미포함, schema 에만 정의).
- `voicedeid/analysis.py` + `scripts/make_analysis_report.py --run-dir <dir>` (출력 `runs/<id>/analysis.md`):
  1. **D1 vs D2(및 D1_LN vs D2_LN) 순서 효과 표**: 조건별 L1(전면/부분/CI), S1(EER — 모드별), R1, O1, U1, U2, E1 분해. 차이·CI 는 `comparisons.csv` 에 있으면 읽고 없으면 같은 부트스트랩 규칙으로 계산.
  2. **E1 누출 원인 분해 표**: 조건별·4분류별 `asr_error` / `detection_miss` / `time_alignment_error` / `other` 건수·비율(`raw.jsonl` 의 `leaks[].cause` + `category`). 전체 표와 범주별 표.
  3. **해석 절**: D1 vs D2 순서 차이의 원인 가설(예: VC 가 ASR·탐지 경계를 흔들어 D2 의 asr_error/detection_miss 가 늘어나는지)을 **표 수치 범위 안에서만** 절제해 서술하고, 추정과 확인된 사실을 구분해 적는다. NaN·n=0 처리 규칙 명시.
- **테스트**: 작은 raw fixture 로 표 집계 일치(allclose), NaN·n=0 처리, 조건 누락 처리.
- 실행: Step 1 파일럿(또는 새 smoke/pilot run) 결과에 대해 `analysis.md` 생성 후 커밋.

### 3-6. [선택 — 여유가 있으면] 실모델 본실험

- Step 1~3-5 가 끝나고 결과가 안정되면 `configs/final.yaml` 로 본실험 실행(예: train 30 / test 24 이상, 가능하면 test 대화 수를 늘려 CI 폭 확인; 표본 수는 파일럿 분산에 근거를 붙여 정한다).
- 실행 후 반드시 3종 통과 확인:
  ```powershell
  python -m voicedeid.verify --run-dir runs/<final_run>
  python scripts/recompute_metrics.py --run-dir runs/<final_run>
  python scripts/make_analysis_report.py --run-dir runs/<final_run>
  ```
- 본실험은 오래 걸린다(파일럿 실측으로 예상 시간 계산). 시작 전 예상 시간을 보고하고, 체크포인트/재개 방법이 없으면 대화 단위로라도 진행 상황을 주기적으로 출력하게 하거나 중단 시 재개 옵션(완료된 dialogue 결과 재사용)을 고려한다. 완료 후 manifest·protocol_hash·code_hash·산출물 경로 보고 → tag.

---

## 5. 테스트·커밋·보고 규칙

- **테스트**: 새 기능마다 `tests/` 에 pytest 추가. 각 단계(기능) 완료 전 `python -m pytest` 전체 통과(기준 69 passed, 신규 테스트 수 포함). 무거운 모델 테스트는 옵트인 마커/환경변수로 분리하고 기본 실행에서는 skip 사유가 보이게 한다.
- **커밋**: 단계·기능별로 커밋(코드+테스트, 산출물은 별도 커밋 가능). 커밋 메시지 한국어. push 전 `git status` 로 `cache/`, `data/`, `.venv/`, `*.wav`, 대용량 파일, 비밀값이 섞이지 않았는지 확인 → `git push origin main` (태그는 `--tags`).
- **단계별 중간 보고**: 각 단계 끝에 아래 최종 양식의 해당 항목만 짧게 요약한다. 차단·미설치·실패는 "확인되지 않음" + 사유 + 시도한 대안으로 적는다.
- **최종 보고 양식** (전체 완료 후 마크다운):

```markdown
## voicedeid OpenCode 작업 완료 보고
1. **환경**: OS / CPU / RAM / GPU / CUDA / Python / venv / torch · faster-whisper · speechbrain · edge-tts · ffmpeg 버전
2. **pytest**: N passed (기존 69 + 신규 M), 소요 시간, 옵트인 slow 테스트 목록
3. **Step 1 파일럿 핵심 수치**: `runs/pilot_limit6_*/report.md` 조건별 표(L1·전면/부분·R1·O1·U1·U2·S1 EER·E1 분해), 실패 수,
   한국어 단어 타임스탬프 오차 통계, ASR 오류 양상 요약, 1건·조건당 소요 시간과 본실험 예상 시간
4. **Step 2 하드닝**:
   - 실제 기록된 모델 가중치 sha256·리비전 (faster-whisper pipeline/eval, ECAPA, edge-tts 캐시 집계 해시)
   - `python -m voicedeid.verify --run-dir ...` 결과(OK/실패 항목), `scripts/recompute_metrics.py` 결과(일치 여부·허용오차·열별 차이)
   - 새 smoke run protocol_hash / code_hash / metrics·comparisons sha256(기존과 비교) / git commit / tag `protocol-v1`
5. **Step 3 결과**: 항목별 구현 여부와 핵심 수치
   - Zeroth-Korean: 판본·화자 수·발화 수, 조건별 S1 EER 표(ignorant/lazy-informed/semi-informed/적응)
   - VC 어댑터: 백엔드·가중치 해시·라이선스, 길이 보존·결정성 확인, 소량 실행 시간·한국어 오류 양상
   - 공격자: 모드별 EER, LDA 대비 PLDA/적응 공격자 변화
   - 탐지기: Ollama 사용 여부·모델, 규칙 단독 대비 R1/L1 변화, 회귀 테스트 결과
   - 분석 리포트: D1 vs D2(±LN) 표, E1 원인 분해(조건·4분류별) 요약, 생성 파일 경로
6. **커밋·푸시**: 커밋 해시 목록 + 메시지, 브랜치, tag, 원격 URL(`https://github.com/leeyonsei78/open_voice_deid.git`) push 결과
7. **미완료·확인 불가·남은 일**: 항목별 사유와 다음에 필요한 것 (추정 금지)
```

---

## 6. 자주 쓰는 명령 (참고)

```powershell
# 테스트
python -m pytest
python -m pytest -q tests/test_verify.py

# mock smoke (수 초~십여 초)
python -m voicedeid.run_experiment --config configs/smoke.yaml

# 실모델 소량 파일럿
python -m voicedeid.run_experiment --config configs/pilot_local_pc.yaml --limit 6

# 하드닝 후 검증·재계산·분석
python -m voicedeid.verify --run-dir runs/<run_id>
python scripts/recompute_metrics.py --run-dir runs/<run_id> --write
python scripts/make_analysis_report.py --run-dir runs/<run_id>

# 프로토콜 동결
python -m voicedeid.verify --freeze --config configs/final.yaml --tag protocol-v1
git push origin main --tags
```

- `--limit N` 은 train·test 대화 수를 각각 N 으로 제한한다(빠른 점검용). `--quiet` 로 진행 로그를 끈다.
- `runs/<run_id>/manifest.json` 의 `failures` 에 실패·재시도 traceback 이 남으니 실행 실패 분석은 항상 여기부터 본다.
