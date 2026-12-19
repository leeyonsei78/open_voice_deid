# 음성 비식별 로컬 프로토타입 실행 보고서 — `pilot_cpu_limit1_timing`

> **데이터 고지**: 모든 대본·음성·개인정보 값은 **100% 허구(합성)** 이며 실제 상담 음성·실제 개인정보를 포함하지 않는다.

## 1. 실행 정보

- 생성 시각: 2026-12-19T20:39:26+09:00
- 프로젝트: `voice-deid-pilot` / 패키지 `voicedeid`
- 설정 파일: `C:\work\open_voice_deid\configs\pilot_local_pc_cpu.yaml`
- **protocol_hash**: `cc83f7f2cb3d947c9cbe8ff91696fb8dc11c5457bdd45dd5f63769e271d6ad98`
- **code_hash**: `e35f9770aeb8fd531f4d26623b50eca497f1332c29275140c4ae96ff6c324136`
- git commit: `1dbdfefb7e1716aa9ed6312104fbe6e4e47c1b64` (branch `feat/pilot-local-pc`, dirty=True)
- seed: `20261218` · 대화 수: train 1 / test 1
- 백엔드: tts=`edge-tts`, asr_pipeline=`faster-whisper:small`, asr_eval=`faster-whisper:large-v3-turbo`, detector=`rule_lexicon_v1`, anonymizer=`mcadams-lpc-warp-v1`, embedder=`speechbrain/spkrec-ecapa-voxceleb`
- 조건: A, B, C, D1, D2, S, D1_LN, S_LN

## 2. 조건별 지표 (test split, 짝지은 비교)

| 조건 | 대화 | 정답항목 | **L1 잔존 누출** (95% CI) | 전면/부분 | R1 탐지 재현율 | O1 과잉 제거 | U1 CER | U2 정확도 | **S1 EER** (최강 공격자) |
|---|---|---|---|---|---|---|---|---|---|
| A | 2 | 32 | 100.0% (100.0%–100.0%) | 81.2% / 18.8% | 0.0% | 0.0% | 1.8% | 100.0% | — |
| B | 2 | 32 | 100.0% (100.0%–100.0%) | 81.2% / 18.8% | 0.0% | 0.0% | 1.8% | 100.0% | — |
| C | 2 | 32 | 25.0% (20.0%–33.3%) | 18.8% / 6.2% | 75.0% | 7.0% | 16.6% | 100.0% | — |
| D1 | 2 | 32 | 25.0% (20.0%–33.3%) | 18.8% / 6.2% | 75.0% | 7.0% | 20.2% | 100.0% | — |
| D2 | 2 | 32 | 25.0% (20.0%–33.3%) | 12.5% / 12.5% | 75.0% | 5.6% | 14.4% | 100.0% | — |
| S | 2 | 32 | 0.0% (0.0%–0.0%) | 0.0% / 0.0% | 0.0% | 0.0% | 11.6% | 100.0% | — |
| D1_LN | 2 | 32 | 25.0% (20.0%–33.3%) | 18.8% / 6.2% | 75.0% | 7.3% | 16.6% | 100.0% | — |
| S_LN | 2 | 32 | 0.0% (0.0%–0.0%) | 0.0% / 0.0% | 0.0% | 2.0% | 14.4% | 100.0% | — |

정의: L1=(전면+부분 누출 항목)/정답 항목, 부분 누출=번호·금액류(주민등록번호·전화·카드·계좌·보험료·보험금 등 금액) 일부 자리만 복원, R1=탐지 스팬이 정답 구간 50% 이상 덮은 항목 비율, O1=잘못 제거된 비대상 시간/전체 비대상 시간, U1=비대상 정답 글자 대비 편집거리, U2=상담유형 분류 정확도(test), S1=EER(50%에 가까울수록 안전).

### E1 누출 원인 분해 (제거를 수행한 조건)

| 조건 | 누출 수 | ASR 오류 | 탐지 누락 | 시간 정렬 오차 | 기타 |
|---|---|---|---|---|---|
| C | 8 | 75.0% (6) | 25.0% (2) | 0.0% (0) | 0.0% (0) |
| D1 | 8 | 75.0% (6) | 25.0% (2) | 0.0% (0) | 0.0% (0) |
| D2 | 8 | 50.0% (4) | 25.0% (2) | 25.0% (2) | 0.0% (0) |
| D1_LN | 8 | 75.0% (6) | 25.0% (2) | 0.0% (0) | 0.0% (0) |

분류 규칙: ① 탐지 스팬이 정답을 못 덮음 → 파이프라인 ASR 이 못 받아썼으면 `asr_error`, 받아썼는데 탐지 실패면 `detection_miss` ② 탐지했는데도 누출 → `time_alignment_error`(여유·경계 부족) ③ 정답 구간 98% 이상 제거 후 누출 → `other`.

## 3. 주 비교 (Holm 보정)

| 비교 | 지표 | a | b | a 값 | b 값 | 차이 (a−b) | 95% CI | p (raw) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| L1_D1_vs_B | L1 | D1 | B | 0.167 | 1.000 | -0.833 | -0.867 – -0.778 | 0.002 | 0.002 |
| L1_D1_vs_D2 | L1 | D1 | D2 | 0.167 | 0.250 | -0.083 | -0.111 – -0.067 | 0.002 | — |

- 주 비교 2개(L1: D1 vs B, S1: D1 vs C)에만 Holm 보정을 적용하고, 나머지(D1 vs D2 등)는 탐색적 결과다.
- L1 차이는 음수(a가 더 낮음=더 안전), S1 차이는 양수(D1의 EER이 더 높음=더 안전)를 뜻한다.
- p 값은 화자 단위 부트스트랩 분포에서 얻은 양측 근사값이다(프로토타입 수준).

## 4. 화자 재식별 S1 — 공격자 수준별 EER

| 조건 | ignorant | lazy_informed | semi_informed |
|---|---|---|---|
| A | — | — | — |
| B | — | — | — |
| C | — | — | — |
| D1 | — | — | — |
| D2 | — | — | — |
| S | — | — | — |
| D1_LN | — | — | — |
| S_LN | — | — | — |

- ignorant: 처리된 등록 음성 vs **원본** 시험 음성. lazy-informed: 처리된 등록 vs 처리된 시험. semi-informed(프로토타입): 같은 변환으로 만든 train split 익명화 음성에 LDA 선형 투영을 적합한 공격자(VPC 2026 의 ECAPA+WavLM 융합 파인튜닝 공격자가 아닌 축소판). 결론은 가장 강한 공격자(semi_informed 우선)로 본다.

## 5. 탐색적 하위 분석 (test split) — 정보 종류별 L1

4분류: 개인정보(개인정보 보호법 제2조) · 고유식별정보(시행령 제19조) · 개인신용정보(신용정보법 제2조 제1호의3다목, 보험료·보험금 포함) · 병력정보(개인정보 보호법 제23조·신용정보법 제33조 제2항) — 설계서의 4분류를 법령 용어에 맞춰 정정.

| 조건 | 개인정보 | 고유식별정보 | 개인신용정보 | 병력정보 |
|---|---|---|---|---|
| A | 100.0% (n=12) | 100.0% (n=2) | 100.0% (n=10) | 100.0% (n=8) |
| B | 100.0% (n=12) | 100.0% (n=2) | 100.0% (n=10) | 100.0% (n=8) |
| C | 16.7% (n=12) | 0.0% (n=2) | 40.0% (n=10) | 25.0% (n=8) |
| D1 | 16.7% (n=12) | 0.0% (n=2) | 40.0% (n=10) | 25.0% (n=8) |
| D2 | 16.7% (n=12) | 0.0% (n=2) | 40.0% (n=10) | 25.0% (n=8) |
| S | 0.0% (n=12) | 0.0% (n=2) | 0.0% (n=10) | 0.0% (n=8) |
| D1_LN | 16.7% (n=12) | 0.0% (n=2) | 40.0% (n=10) | 25.0% (n=8) |
| S_LN | 0.0% (n=12) | 0.0% (n=2) | 0.0% (n=10) | 0.0% (n=8) |

| 조건 | 남 | 여 | 40s |
|---|---|---|---|
| A | — | 100.0% | 100.0% |
| B | — | 100.0% | 100.0% |
| C | — | 25.0% | 25.0% |
| D1 | — | 25.0% | 25.0% |
| D2 | — | 25.0% | 25.0% |
| S | — | 0.0% | 0.0% |
| D1_LN | — | 25.0% | 25.0% |
| S_LN | — | 0.0% | 0.0% |

하위 분석은 표본이 작아 **탐색 결과**로만 표시한다.

## 6. 실패·재시도 기록

- [train] train_claim_v1_p0_000 A (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 A (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 B (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 B (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 C (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 C (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 D1 (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 D1 (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 D2 (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 D2 (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 S (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 S (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 D1_LN (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 D1_LN (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 S_LN (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [train] train_claim_v1_p0_000 S_LN (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 A (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 A (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 B (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 B (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 C (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 C (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 D1 (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 D1 (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 D2 (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 D2 (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 S (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 S (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 D1_LN (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 D1_LN (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 S_LN (attempt 0): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'
- [test] test_claim_v2_p0_000 S_LN (attempt 1): OSError: [WinError 1314] 클라이언트가 필요한 권한을 가지고 있지 않습니다: 'C:\\Users\\user\\.cache\\huggingface\\hub\\models--speechbrain--spkrec-ecapa-voxceleb\\snapshots\\0f99f2d0ebe89ac095bcc5903c4dd8f72b367286\\hyperparams.yaml' -> 'C:\\work\\open_voice_deid\\cache\\ecapa\\hyperparams.yaml'

## 7. 주의 사항

- 이 처리는 익명화를 보장하지 않는다 → 논문에는 '재식별 위험 감소'로 쓴다.
- mock 실행 수치는 파이프라인 기능 검증용이며, 실제 모델·실제 음성 성능은 파일럿에서 확인해야 한다.
- 모델 라이선스·법령 근거는 `docs/프로토타입_노트.md` 및 사전조사 보고서 참조.
