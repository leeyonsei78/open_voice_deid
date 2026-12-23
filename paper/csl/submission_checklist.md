# CSL 투고 체크리스트 — `open_voice_deid` → *Computer Speech & Language*

- 작성: 2026-12-23 (KST), 브랜치 `paper/csl-submission`
- 대상: Elsevier *Computer Speech & Language* (ISSN 0885-2308 / eISSN 1095-8363), SCIE, JCR 2025 Q3·IF 3.0 (2024 Q2·IF 3.4), 하이브리드 구독형 `$0` (OA APC 미선택)
- **최종 Submit는 사용자 직접. 이 패키지에서 실제 투고·제출은 하지 않았다.**

## 1. CSL 투고 요건 대조

| 요건 (가이드 기준) | 상태 | 근거 / 확인 방법 |
|---|---|---|
| 초록 ≤ 250 단어 | PASS (247 단어) | `manuscript.md` Abstract; `python paper/csl/verify_submission.py` |
| 키워드 1–7 | PASS (6개) | `manuscript.md` Keywords 줄 |
| Highlights 필수, 3–5불릿, 각 ≤ 85자 | PASS (5불릿, 57–73자) | `highlights.md`; 별도 파일로 제출(제출 시 `Highlights.docx`로 저장) |
| 번호제 참고문헌(인용 순) | PASS (50편, 첫 인용 순 번호, 1..50 연속) | `manuscript.md` References; `references_verified.md` |
| 표·그림 본문 인용 일치 | 초안 수준 PASS (Table 1–8, A1, B1, C1; Figure 1–4 placeholders) | `figures/README.md` — 그림 파일은 아직 없음 |
| Declaration of competing interest | 포함(초안) | `manuscript.md` / `declarations.md` — 고용 언급 문구는 사용자 결정 |
| CRediT | 포함(단독저자 12역할) | `declarations.md` |
| Data availability | 포함(초안) | 아카이브 `open_voice_deid_eval_v1.zip`(47파일, SHA-256 `a6fb1cd8…7b48`) 생성·검증 완료(2026-12-23). Zenodo/OSF 업로드 후 DOI만 기입 |
| 생성형 AI 사용 고지 | 포함(Anthropic Claude) | Elsevier 표준 문구 형식 |
| LaTeX 템플릿 | 미작성 | 투고 시 elsarticle(번호제)로 변환 예정 — 남은 작업 |
| Graphical abstract | 해당 없음(선택) | — |
| 스콥: spoken language processing | 적합 | 음성 신호 처리·화자인식·평가 도구·한국어 음성 |
| **구독형(Subscription) 선택 → `$0`** | 제출 화면에서 선택 필요 | OA를 선택하면 APC가 붙으므로 반드시 Subscription 경로 |

## 2. 수치·표기 정합성

- 모든 실험 수치는 `docs/본실행_기록.md` 표와 `drafts/open_voice_deid_저널스콥게이트_설계_20261223.md`의 값만 사용했다.
- M2 값은 2026-12-23 집 PC `runs\main_cpu_rule_v1\comparisons.csv`·`runs\main_cpu_llm_v1\comparisons.csv` 스크린샷에서 추출한 `L1_D1_vs_B`·`S1_D1_vs_C`·`L1_D1_vs_D2`·`S1_D1_vs_D2` 4행씩과 `p_holm` 출력을 그대로 반영했다(추정 없음).
- M4 아카이브는 `open_voice_deid_eval_v1.zip`(47파일, run 5개), SHA-256 `a6fb1cd8b386933869eff7a48e79e3ff973c95e4f576be69abac41660fb77b48`, 압축 해제 후 `voicedeid.verify` `ok: true`(records 432, errors·warnings 없음)·`recompute_metrics.py` `재계산 일치: metrics.csv, comparisons.csv`로 확인한 값이다. Zenodo/OSF 업로드와 DOI는 아직 하지 않았다.
- 보고서 표에 없는 값(A/B 기준선의 L1 등, U2)은 만들어 넣지 않고 "보고 범위 밖"으로 두었고, A/B 행은 아카이브 `metrics.csv` 참조로 안내했다.
- 이론·추정·사후 분석은 본문에서 "post hoc" 등으로 표시했다.
- M1 E1 원인 분해(Table 7)는 2026-12-23 전달된 `analysis.md` 두 개(`main_cpu_rule_v1`·`main_cpu_llm_v1`)의 값만 그대로 반영했다(추정 없음).
- 표현 원칙: "익명화 보장" 대신 "재식별 위험·잔존 누출의 감소"로 통일. `verify_submission.py`가 금지 표현을 검사한다.

## 2-1. 표·그림 목록 (보고서 T1–T7 · F1–F4 대조 + Table 8 M2)

| 번호 | 위치 | 내용 | 상태 |
|---|---|---|---|
| Table 1 | §3.2 | 4분류·법령 근거·하위유형·수사형 숫자 | 초안 완료 |
| Table 2 | §3.3 | 조건 A/B/C/D1/D2/S/D1_LN/S_LN 정의 (D2_LN 미실행 주석) | 초안 완료 |
| Table 3 | §4.4 | 데이터·모델·환경 | 초안 완료 |
| Table 4 | §6.1 | Rule vs LLM: C/D1/D2/D1_LN × L1·R1·O1·U1 + Δ CI | 초안 완료(보고서 값) |
| Table 5 | §6.2 | 대상 단위 2×2 (153 vs 3, 4분류) | 초안 완료 |
| Table 6 | §6.4 | Zeroth S2 EER (α 0.90/0.80/0.70 3점) | 초안 완료 |
| Table 7 | §6.3 | E1 원인 분해 (조건×4분류×4원인, rule·LLM 두 run) | 초안 완료(2026-12-23 M1 반영) |
| Table 8 | §6.3 | M2 주 비교·순서 효과 (`L1_D1_vs_B`, `S1_D1_vs_C`, `L1_D1_vs_D2`, `S1_D1_vs_D2`; p_raw·p_holm) | 초안 완료(2026-12-23 반영) |
| Table A1 | Appendix A | 코드 기준 법령 매핑 상세 | 초안 완료 |
| Table B1 | Appendix B | run별 raw행·임베딩·소요시간 | 초안 완료 |
| Table C1 | Appendix C | 합성 예시 6건 (rule vs LLM) | 초안 완료 |
| Figure 1 | §4.1 | 파이프라인 개요도 | **placeholder (파일 없음)** |
| Figure 2 | §6.1 | 조건별 L1·R1 (rule vs LLM) | **placeholder (파일 없음)** |
| Figure 3 | §6.4 | α 민감도 (EER·U1, α 0.90/0.80/0.70 3점) | **placeholder (파일 없음)** |
| Figure 4 | §6.2 | 잔존 누출 예시 (합성) | **placeholder (파일 없음)** |

사양은 `figures/README.md`. 표는 본문 Markdown으로 이미 들어 있고, 그림은 파일만 만들면 된다.

## 3. 남은 빈칸 (집 PC 작업 → 원고 반영)

| 표시 | 원고 위치 | 채우는 방법 | 산출물 |
|---|---|---|---|
| `M1-PENDING` (Table 7) | §6.3 E1 원인 분해 | `scripts\make_analysis_report.py --run-dir runs\main_cpu_rule_v1` / `..._llm_v1` | **반영 완료**(2026-12-23, §6.3 Table 7·해설: rule 4조건 60–66건, LLM 22–32건) |
| ~~`M2-PENDING`~~ → Table 8 | §6.3 D1−D2 CI·주 비교 | `comparisons.csv`의 `L1_D1_vs_B`, `S1_D1_vs_C`, `L1_D1_vs_D2`, `S1_D1_vs_D2` 추출 | **반영 완료**(2026-12-23, §6.3 Table 8) |
| ~~`PLACEHOLDER: A/B rows`~~ | Table 4 아래 Note | `runs\main_cpu_rule_v1\metrics.csv`의 A·B·S 행으로 보조표 추가(선택) | 표 추가 없이 "A/B metrics included in the archived `metrics.csv`"로 정리(2026-12-23) |
| ~~`[pending deposit after M4]`~~ | Data availability | `scripts\make_archive.py` → Zenodo/OSF/GitHub Release → DOI 기입 | **아카이브 생성·검증 완료**(47파일, SHA-256 `a6fb1cd8…7b48`, `verify ok: true`, `재계산 일치`). 문구를 "요청 시 제공 + 수락 후 공개 저장소에 영구 DOI로 예치"로 정리(2026-12-23). 업로드 후 DOI만 기입 |
| Figure 1–4 | 본문 4곳 | `figures/README.md` 사양대로 작성 | PDF/PNG 4개 |

## 4. 사용자가 정할 것

1. **제목** — 초안은 보고서 가제를 그대로 사용:
   - 주 가제(현 초안): *Redact, Then Convert: A Reproducible Evaluation of Combined Content Redaction and Voice Conversion for De-identifying Korean Insurance Call Recordings*
   - 대안 1: *Voice De-identification for Korean Insurance Calls: Pairing Sensitive-Span Redaction with Voice Conversion and LLM-Assisted Detection*
   - 대안 2: *Order, Leakage, and Speaker Identity: Evaluating Combined Audio Redaction and Voice Conversion on Synthetic and Zeroth-Korean Speech*
2. **라이선스** — 이 브랜치에서 제안값으로 파일을 추가함: 코드 MIT (`LICENSE`), 합성 데이터·평가 기록 CC BY 4.0 (`DATA_LICENSE.md`). 대안: CC BY-NC 4.0(연구 전용) 또는 데이터만 CC0. Zenodo deposit 전에 확정 필요.
3. **저자 표기** — 현재 `Jongjae Lee`, `Independent Researcher, Seoul, Republic of Korea`, ORCID `0009-0001-2693-1482`, 이메일 `privat@naver.com`(2026-12-23 통일). 영문 이름 표기(예: `Jongjae Lee` vs `Jong-Jae Lee`), 소속 문구 확인.
4. **고용/경쟁이익 문구** — 보험사 프라이버시·법무 부서 재직 사실을 Declaration of competing interest 또는 cover letter에 한 줄로 밝힐지(권장: 밝힘). 초안에는 결정 대기 주석으로 표시.
5. **아카이브 게재처** — Zenodo(DOI 무료) / OSF / GitHub Release 중 선택. 어디든 `scripts/make_archive.py` 산출 zip과 `.sha256`을 올리면 된다.
6. **M3 확장(α 0.60·0.97) — 이번 투고 제외(2026-12-23 결정)** — α 0.90/0.80/0.70 3점 결과로만 서술한다. 더 넓은 α 구간(예: 0.60, 0.97)·학습형 VC(예: Seed-VC)·실제 콜 데이터 검증은 향후 연구/심사 보완(revision) 항목으로 원고에 명시했다.

## 4-1. 집 PC 복사·붙여넣기 블록

M1·M4 PowerShell 블록(심사 보완 시 선택 실행하는 M3 블록 포함)과 “무엇을 전달하면 되는지”는 `home_pc_blocks.md`에 한 번에 정리했다. 2026-12-23 기준 블록 1(M1·M2)과 블록 3의 M4 아카이브까지 모두 실행 완료돼 원고에 반영됐다.

## 5. 제출 직전 남은 작업 (예상)

- [x] M2 비교표(§6.3 Table 8) 반영 — 2026-12-23 완료
- [x] M1 `analysis.md` 2개(`main_cpu_rule_v1`·`main_cpu_llm_v1`)를 받아 Table 7 반영 — 2026-12-23 완료
- [ ] 아카이브(`open_voice_deid_eval_v1.zip`, 47파일, SHA-256 `a6fb1cd8…7b48`) Zenodo/OSF 업로드 → DOI 확보 → Data availability DOI 자리 기입 (0.5–1h). 현재 문구는 "요청 시 제공 + 수락 후 영구 DOI로 예치"
- [ ] Figure 1–4 작성 (0.5–1일; 데이터 표는 이미 있어 그림만) — 또는 그림 없이 표만으로 초기 투고하는 선택지도 있음(편집자 허용 여부 확인)
- [ ] LaTeX(elsarticle, numbered) 또는 Elsevier DOCX 템플릿으로 변환, 제출용 `Highlights.docx`·cover letter 별도 파일화
- [ ] 모든 참고문헌 최종 재확인(특히 `vpcattacker` URL, 법령 시행일)
- [ ] 제출 화면에서 논문 유형(Full Length Article), **Subscription** 경로 선택, ORCID 연결, AI 사용 고지 확인
- [ ] 사용자 직접 Submit

이번 투고에서 제외(향후 연구/심사 보완 항목): M3 α 0.60·0.97 확장(약 2h, 집 PC), 학습형 VC(예: Seed-VC), 실제 콜 데이터 검증.

## 6. 쪽수 추정

- 현재 `manuscript.md` 본문(참고문헌·표·부록 포함) 약 11,600 단어(2026-12-23 `verify_submission.py` 기준). 주표 Table 1–8·부록표 3개·그림 4 placeholder.
- 대략적인 인쇄 쪽수(11–12pt 단편, Elsevier 조판 기준): 본문 약 21–25쪽 + 표·그림·참고문헌(50편) 약 6–8쪽 → **약 27–33쪽**.
- 이중 줄간격 투고 원고(1쪽 ≈ 250–300 단어) 기준으로는 약 36–42쪽. CSL 가이드에서 쪽수 상한은 확인되지 않았다(투고 전 원문 가이드 재확인).
- 보고서 목표 22–28쪽에 근접. 참고문헌 50편은 이 분야 평가 논문치고 과도하지 않다.

## 7. 참고문헌 확인 상태 요약

- 총 50편, 모두 본문 인용 순 번호와 일치. 상세 표: `references_verified.md`.
- Crossref API로 서지 확인: CSL 5편(10.1016/j.csl.*), VoicePrivacy 2020/2022, McAdams, TIFS/TASLP/LSP 계열, Speech Sanitizer, ACL/NAACL 계열, ECAPA, kNN-VC 등.
- arXiv API 확인: VPC 2024 plan, Trustera, Speech Content Masking, SecureSpeech, CASA, streaming cascade, FreeVC, Whisper, SpeechBrain.
- doi.org → KoreaScience 연결 확인(JKIISC, IEMEK 2편; Crossref 비등재).
- URL 응답 확인(2026-12-23): OpenSLR 40, faster-whisper, edge-tts, Ollama, VPC 2026 페이지.
- 재확인 권장: `vpcattacker` URL(사전조사 문서에서만 확인), 법령·PIPC 가이드라인 시행일.
