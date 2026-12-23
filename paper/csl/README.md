# paper/csl — *Computer Speech & Language* 투고 준비 패키지

`open_voice_deid` 논문을 Elsevier *Computer Speech & Language* (CSL)에 투고하기 위한 초안
패키지다. 2026-12-23 사용자 결정("둘 다 진행. 음성은 Q3로")에 따라 `paper/csl-submission`
브랜치에서 작성했다. **실제 투고·제출은 하지 않았고, 최종 Submit은 사용자가 직접 한다.**

## 파일 지도

| 파일 | 내용 |
|---|---|
| `manuscript.md` | 원고 초안(영문). 초록·키워드·본문 1–9장·CRediT·COI·Funding·Data availability·AI 고지·부록 A–C·번호제 참고문헌 50편 |
| `highlights.md` | Elsevier 필수 Highlights 5불릿(각 ≤85자). 제출 시 `Highlights.docx`로 저장 |
| `cover_letter.md` | 커버레터(에디터 앞, companion work 경계 문단 포함) |
| `declarations.md` | COI·CRediT·Funding·Data availability·AI 고지 (원고와 동일 문구) |
| `references_verified.md` | 참고문헌 50편의 DOI/식별자와 확인 방법·확인 상태 |
| `submission_checklist.md` | CSL 요건 대조, 남은 빈칸(M1–M4 매핑), 사용자 결정 사항, 쪽수 추정 |
| `verify_submission.py` | 초록 단어수·키워드·하이라이트 글자수·인용 번호 순서·필수 절·금지 표현 자동 점검 |
| `home_pc_blocks.md` | 집 PC에서 복사해 붙여넣을 M1·M2·M4 PowerShell 블록(심사 보완 시 선택 실행하는 M3 블록 포함)과 전달물 안내 |
| `figures/README.md` | Figure 1–4 placeholder 사양(아직 그림 파일 없음) |

## 상태 한눈에

- **원고**: 보고서의 가제로 전체 목차(1–9장 + 부록)를 초안 수준으로 작성. 수치는
  `docs/본실행_기록.md`과 `comparisons.csv`의 실제 값만 사용했고, 아직 없는 값은
  `[[M1-PENDING]]`·`PLACEHOLDER`로 남겨 두었다(추정으로 채우지 않음). M2 비교표
  (`comparisons.csv`의 L1·S1 주 비교와 D1 vs D2)는 2026-12-23 §6.3 Table 8로 반영했다.
  M4 아카이브(`open_voice_deid_eval_v1.zip`, 47파일)는 SHA-256
  `a6fb1cd8…7b48`로 생성·검증(`verify ok: true`·`재계산 일치`)했으며 Zenodo/OSF 업로드와
  DOI만 남았다. M3(α 0.60·0.97)는 이번 투고에서 제외했고(α 0.90/0.80/0.70 3점만 보고),
  더 넓은 α 구간·학습형 VC(예: Seed-VC)·실제 콜 데이터 검증은 향후 연구/심사 보완(revision)
  항목으로 원고에 명시했다. 교신 이메일은 `privat@naver.com`으로 통일했다.
- **그림**: Figure 1–4 모두 placeholder. `figures/README.md`에 사양만 있음.
- **로컬 정리**: `LICENSE`(MIT, 코드), `DATA_LICENSE.md`(CC BY 4.0, 합성 데이터·평가 기록 —
  제안), `scripts/make_archive.py`(M4 아카이브 빌더), `docs/CSL_제출_아카이브와_데이터접근.md`,
  `README.md`의 데이터 접근 안내, `.gitignore` 조정.
- **집 PC 작업**: M2·M4는 2026-12-23 반영 완료. 남은 것은 M1 `analysis.md` 2개 전달·반영
  (`[[M1-PENDING]]`, Table 7)과 (심사 보완 시 선택) α 확장이다. `submission_checklist.md` §3과
  `home_pc_blocks.md` 참고.

## 검증

```bash
python paper/csl/verify_submission.py
pytest tests/test_make_archive.py -q
```
