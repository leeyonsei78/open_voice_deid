# voicedeid — 보험 상담 음성 비식별 로컬 프로토타입

프로젝트 임시명 `voice-deid-pilot` · 패키지 `voicedeid` · Python 3.12

> ⚠️ **데이터 고지**: 이 저장소가 만드는 대본·음성·이름·번호·주소·금액은 **100% 허구(합성)** 다.
> 실제 상담 전화, 실제 고객·상담사 개인정보는 **절대 넣지 않는다**. (회사 내부망의 실제 음성은 이 프로토타입의 범위 밖)

「보험 상담 음성의 비식별 처리: 실험 설계서」(2026-12-18)의 로컬 프로토타입 구현:
합성음 생성 → 음성인식(ASR) → 비식별 대상 구간 탐지 → 구간 제거(묵음·삐·대체음) → 목소리 변환 →
잔존 누출(L1)·화자 재식별(S1)·탐지 재현율(R1)·오류 원인(E1)·과잉 제거(O1)·문자 오류(U1)·상담 유형 정확도(U2) 평가.

---

## 1. 비식별 대상 정보 4분류 (법령 용어 기준)

설계서 원문의 4분류(직접 식별정보·신용정보·병력정보·간접 식별정보)를 **법령 용어에 맞춰** 아래와 같이 정리했다.
('민감정보' 는 「개인정보 보호법」 제23조의 법적 용어이므로 이 프로젝트의 분류명으로 쓰지 않는다.)

| 분류 (`Category`) | 하위 유형 (subtype) | 예 (가상) | 법적 근거 |
|---|---|---|---|
| **개인정보** (`PERSONAL_INFO`) | name, phone, address, workplace, family, rare_event | 이름·전화번호·주소·직장·가족관계·희귀한 사건 | 개인정보 보호법 제2조 |
| **고유식별정보** (`UNIQUE_ID`) | rrn | 주민등록번호 | 개인정보 보호법 시행령 제19조 (주민등록번호·여권번호·운전면허번호·외국인등록번호 — 현재는 rrn 만 탐지) |
| **개인신용정보** (`CREDIT_INFO`) | card, account, premium, payout, amount, loan, card_debt, delinquency… | 카드번호·계좌번호·**보험료**·**보험금·환급금**·소득·대출·연체 금액 | 신용정보법 제2조 제1호의3다목 (보험상품 종류·기간·보험료 등 보험계약 정보 및 보험금 청구·지급 정보) |
| **병력정보** (`MEDICAL`) | disease, surgery, medication, test | 병명·수술·투약·검사 | 개인정보 보호법 제23조(건강에 관한 정보)·신용정보법 제33조 제2항(질병·상해 정보) |

### 숫자로 표현되는 비식별 대상 (숫자형 + 한국어 수사형 모두)

- **주민등록번호** — `000101-0000000`, `공공공육공육에 공공공공공공공`
- **전화번호** — `010-1234-5678`, `공일공에 일이삼사오육칠팔`
- **카드번호** — `1234-5678-9012-3456`
- **계좌번호** — `110-123-456789`
- **주소** — `가상구 허구로 123` (도로명+번호 규칙)
- **보험료(**`premium`**)** — `120,000원`, `십이만 원`, `팔만 오천 원`, `85,000원`
- **보험금·환급금(**`payout`**)** — `350만원`, `1,250,000원`, `삼백오십만 원`, `12만 3천 원`
- **그 밖의 금액(**`amount`**)** — 소득·대출·연체 등: `320만원`, `3,600만원`, `3만 5천 원`

금액 문맥 트리거: `보험료`·`납입` → premium, `보험금`·`해지환급금`·`환급금`·`청구액`·`수령액`·`지급액`·`보장금액` → payout,
`월급`·`연봉`·`소득`·`급여`·`수입`·`대출`·`연체`·`갚` → amount. 트리거가 없으면 단독 금액(`amount`, 신뢰도 0.72)으로 잡는다.
번호·금액류는 일부 자리만 복원되면 **부분 누출**로 따로 센다.

## 2. 짝지은 비교 조건 (같은 음성에 모든 조건 적용)

| 조건 | 목소리 변환 | 대상 구간 제거 | 의미 |
|---|---|---|---|
| `A` | ✗ | ✗ | 원본 기준선 |
| `B` | ✓ | ✗ | 목소리 변환만 |
| `C` | ✗ | ✓ | 제거만 (ASR→탐지→제거) |
| `D1` | ✓ (제거 후) | ✓ | 원본에서 ASR→탐지→제거 → 그 다음 VC |
| `D2` | ✓ (제거 전) | ✓ | **먼저 VC → 변환된 오디오에서 다시 ASR·탐지** → 제거 |
| `S` | ✗ | 정답 구간 그대로 | 오라클 제거(탐지가 완벽할 때의 한계) |
| `D1_LN` / `D2_LN` / `S_LN` | (해당 조건과 같음) | 번호·금액 구간을 균일 길이로 | 길이 정규화 제거 변형 |

지표: **L1** 잔존 누출률(주), **S1** 화자 EER(주, ignorant/lazy-informed/semi-informed), **R1** 탐지 재현율,
**E1** 누출 원인 비율(asr_error / detection_miss / time_alignment_error / other), **O1** 과잉 제거율, **U1** 비대상 문자 오류율(CER), **U2** 상담 유형 분류 정확도.
불확실성은 화자 단위 부트스트랩 95% CI, 주 비교 2개(L1: D1 vs B, S1: D1 vs C)에 Holm 보정.

## 3. 폴더 구조

```
prototype/
├─ voicedeid/
│  ├─ schema.py          자료 구조(dataclass)·Category(4분류)·조건 정의·JSON 직렬화
│  ├─ ko_text.py         숫자 수사 정규화(공일공→010), 금액 파서(12만 3천 원·삼백오십만 원), 정규화·편집거리
│  ├─ scripts_gen.py     보험 상담 가상 대본 생성기(100% 허구, seed 결정적, split 분리)
│  ├─ tts.py             합성음: mock(톤 코덱) / edge_tts(WordBoundary→글자 시각 정렬)
│  ├─ asr.py             ASR: mock(톤 해독+오류 모의) / faster_whisper(word_timestamps)
│  ├─ detect.py          비식별 대상 구간 탐지(번호·금액 규칙, 주소·이름 문맥, 사전/약한용어, Ollama 자리)
│  ├─ redact.py          구간 제거(silence/beep/substitute), 병합, 길이 정규화
│  ├─ vc.py              목소리 변환: McAdams(독자 DSP)·NoAnonymizer·MockVc·kNN-VC/FreeVC 자리
│  ├─ conditions.py      A/B/C/D1/D2/S(+LN) 실행기 (step_vc/asr/detect/redact 경계)
│  ├─ metrics.py         L1·R1·E1·O1·U1·U2·S1(EER·임베딩), 부트스트랩, Holm
│  ├─ manifest.py        protocol_hash·code_hash·git·모델 정보·환경·실패 기록
│  └─ run_experiment.py  CLI → raw.jsonl · metrics.csv · comparisons.csv · report.md · manifest.json
├─ configs/
│  ├─ smoke.yaml           샌드박스용(모든 백엔드 mock)
│  ├─ smoke_edge_tiny.yaml 샌드박스 소량 확인용(edge-tts + faster-whisper tiny/base, 대화 3개)
│  └─ pilot_local_pc.yaml  집 PC 실제 모델용(edge-tts, faster-whisper small/large-v3, ECAPA, McAdams)
├─ tests/                pytest 69개
├─ docs/프로토타입_노트.md  설계 결정·법령 매핑·라이선스·한계·다음 단계
├─ OPENCODE_PROMPT.md    집 PC OpenCode 용 작업 지시문(파일럿 → 재현성 하드닝 → 본실험 확장)
├─ runs/                 실행 결과(run_id 별 폴더)
├─ requirements.txt · pyproject.toml
```

## 4. Quickstart (Windows PowerShell)

```powershell
cd work\voice_deid\prototype
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1; python -m pip install -U pip; pip install -r requirements.txt; pytest; python -m voicedeid.run_experiment --config configs/smoke.yaml
```

- 결과: `runs\smoke_<타임스탬프>\report.md` (같이 `raw.jsonl`, `metrics.csv`, `comparisons.csv`, `manifest.json`)
- 빠른 점검: `python -m voicedeid.run_experiment --config configs/smoke.yaml --limit 4`

### 집 PC 실제 모델 파일럿

```powershell
pip install edge-tts faster-whisper speechbrain torch; python -m voicedeid.run_experiment --config configs/pilot_local_pc.yaml
```

- `edge-tts` 는 합성음(외부 API, 공개·합성 자료에만)이고 ffmpeg 가 PATH 에 있어야 한다.
- `faster-whisper` pipeline(`small`)과 eval(`large-v3`)을 서로 다른 모델로 둔다(평가 모델은 처리에 쓰지 않은 모델).
- GPU 가 있으면 `pilot_local_pc.yaml` 에서 `device: cuda`, `compute_type: float16` 로 바꿔도 된다.
- kNN-VC / FreeVC 어댑터는 아직 자리만 있다(`vc.py` → `NotImplementedError`).

## 5. 재현성

- `manifest.json`: `protocol_hash`(설정 정규화 JSON sha256) · `code_hash`(패키지 .py 해시) · git commit · 모델 id/리비전 ·
  환경(python/numpy/scipy/플랫폼) · seed · **실패·재시도 기록**(`failures`).
- `raw.jsonl`: (대화 × 조건) 원시 기록 — 탐지 스팬, 제거 구간, 항목별 누출 판정·원인, 파이프라인/평가 전사문.
- 실패한 (대화, 조건)은 `max_retries` 만큼 재시도하고 모두 기록한다.

## 6. 주의 · 한계

- 설계서대로 이 처리는 **익명화를 보장하지 않는다** → '재식별 위험 감소'로 표현한다.
- `smoke.yaml` 의 mock 백엔드는 **실제 음성이 아니다**. 글자마다 25ms 톤 칩을 부호화한 합성 신호를 다시 해독하고
  인식 오류·시간 지터를 모의한다. 수치는 파이프라인 기능 검증용이며 실제 음성·실제 모델 성능이 아니다.
- mock 실행에서는 McAdams 가 톤 코덱을 해독 불가로 만들기 때문에 구간별 무작위 EQ(`MockVcAnonymizer`)를 대신 쓴다.
  McAdams 는 실제 음성 파일럿과 단위 테스트에서 검증한다.
- 자세한 한계·미구현·다음 단계: [`docs/프로토타입_노트.md`](docs/프로토타입_노트.md)
- GPL 코드(VoicePrivacy 2026 저장소 등)는 복사하지 않았다. 공개 모델/알고리즘만 쓴다.
- 원격 저장소: `origin` = https://github.com/leeyonsei78/open_voice_deid.git (기본 브랜치 `main`).

## 7. 데이터·코드 접근과 라이선스

- **코드**: MIT License ([`LICENSE`](LICENSE)) — `voicedeid/`, `scripts/`, `tests/`, `configs/`.
- **합성 데이터·평가 기록**: CC BY 4.0 제안 ([`DATA_LICENSE.md`](DATA_LICENSE.md)). 대본·이름·번호·주소·금액은 100% 허구이며
  실제 상담 음성·고객 개인정보는 들어 있지 않다. 확정은 저자 확인 후.
- **합성 대화 재생성**: `python -c "from voicedeid.scripts_gen import generate_split; ..."` 또는 `scripts_gen.py`를
  seed `20261218`로 실행하면 train 30 + test 24 대화가 그대로 나온다(오디오는 edge-tts로 별도 합성).
- **Zeroth-Korean**(화자 재식별 축): OpenSLR 40(https://openslr.org/40, CC BY 4.0)에서 받아 `data/zeroth/`에 두며,
  원음은 이 저장소와 아카이브에 넣지 않는다.
- **평가 기록 아카이브**: `runs/`는 gitignore 대상이므로, 공개용 zip은 집 PC에서
  `python scripts/make_archive.py --out dist\open_voice_deid_eval_v1.zip --runs main_cpu_rule_v1 main_cpu_llm_v1 zeroth_s2_a090 zeroth_s2_a080 zeroth_s2_a070`
  으로 만든다(원음 제외, manifest·metrics·comparisons·raw·embeddings·analysis 포함, SHA-256 고정).
  공개 범위·게재처·검증 절차: [`docs/CSL_제출_아카이브와_데이터접근.md`](docs/CSL_제출_아카이브와_데이터접근.md).
- **CSL 투고 패키지**: [`paper/csl/README.md`](paper/csl/README.md) (원고 초안·Highlights·커버레터·선언문·체크리스트).

## 8. 집 PC OpenCode 로 이어서 작업하기

집 PC의 OpenCode 에이전트가 `git pull` 후 바로 읽고 실모델 파일럿·재현성 하드닝·본실험 확장을 수행할 수 있도록 작업 지시문을 [`OPENCODE_PROMPT.md`](OPENCODE_PROMPT.md) 에 두었다.

```powershell
cd <저장소 루트>        # pyproject.toml, voicedeid\, configs\ 가 있는 폴더
git pull origin main
opencode               # OpenCode 실행 (이미 켜 둔 세션이면 그대로)
```

OpenCode 대화창에 아래 중 하나를 넣으면 된다.

- `OPENCODE_PROMPT.md 파일을 읽고, 그 지시대로 Step 1부터 순서대로 수행해줘.`
- 또는 `OPENCODE_PROMPT.md` 내용 전체를 그대로 붙여넣기

포함 범위: **Step 1** 집 PC 환경 점검 + 실모델 소량 파일럿(`configs/pilot_local_pc.yaml --limit 6`) → **Step 2** 재현성 하드닝(가중치 해시·환경 메타·`python -m voicedeid.verify`·`scripts/recompute_metrics.py`·프로토콜 동결) → **Step 3** 본실험 확장(Zeroth-Korean 어댑터 · kNN-VC/FreeVC · semi-informed 공격자 고도화 · Ollama 탐지기 · D1/D2·E1 분석 리포트) → **Step 4** 테스트·커밋·보고.

### 재현성 하드닝 명령

```powershell
python -m voicedeid.verify --run-dir runs\<run_id>
python scripts\recompute_metrics.py --run-dir runs\<run_id>
python scripts\make_analysis_report.py --run-dir runs\<run_id>
python -m voicedeid.verify --freeze --config configs\final.yaml --tag protocol-v1
```

새 run은 `embeddings.jsonl`과 산출물 sha256을 `manifest.json`에 저장한다. 검증기는
산출물을 수정하지 않으며, 재계산기의 `--write`는 `recomputed\` 아래에만 쓴다.
Zeroth-Korean을 사용할 때는 `configs/zeroth_s1.yaml`과 로컬 `data/zeroth/`를
사용하고, 원음은 커밋하지 않는다.
