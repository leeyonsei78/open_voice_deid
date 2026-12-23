# 집 PC 실행 블록 (M1·M2·M4, 선택 M3) — 복사해서 PowerShell에 붙여넣기

- 대상 저장소: `C:\work\open_voice_deid` (집 PC, Windows PowerShell)
- 전제: `.venv`(torch CPU, faster-whisper, speechbrain, edge-tts, ollama)와 `runs\` 5개 본실행이 이미 있음.
- 브랜치: `paper/csl-submission` (코드 `voicedeid\*.py`는 태그 `main-protocol-v1`과 **동일** — 문서·스크립트만 추가됨).
- 블록 구성: M1+M2 → M4가 이번 투고용이다. M3(α 0.60·0.97)는 2026-12-23 결정으로 이번 투고에서 제외했고, **심사 보완(revision) 시에만 실행하는 선택 블록**이다. 각 블록은 독립적으로 복사·실행 가능.
- **실행 상태(2026-12-23)**: 블록 1의 M2 추출과 블록 3(M4 아카이브)은 실행 완료돼 `paper/csl`(§6.3 Table 8·Data availability)에 반영했다. 블록 1의 `analysis.md` 2개(M1)는 집 PC에서 생성됐으나 아직 전달 전이라 `[[M1-PENDING]]`(Table 7)이 남아 있다.

---

## 블록 1 — M1(E1·순서 요약) + M2(비교 CI 추출), 약 1시간 이내 (재실행 없음)

```powershell
Set-Location C:\work\open_voice_deid
git fetch origin
git checkout paper/csl-submission
git pull origin paper/csl-submission
$py = ".venv\Scripts\python.exe"

# M1: analysis.md 생성 (D1/D2 순서 요약 + 조건×4분류 E1 원인표)
& $py scripts\make_analysis_report.py --run-dir runs\main_cpu_rule_v1
& $py scripts\make_analysis_report.py --run-dir runs\main_cpu_llm_v1

# M2: comparisons.csv에서 주 비교(L1 D1 vs B, S1 D1 vs C)와 D1−D2 대응 CI 출력
foreach ($r in "main_cpu_rule_v1","main_cpu_llm_v1") {
  Write-Host ""
  Write-Host "==== $r comparisons.csv ===="
  Import-Csv "runs\$r\comparisons.csv" |
    Where-Object { $_.id -in "L1_D1_vs_B","S1_D1_vs_C","L1_D1_vs_D2","S1_D1_vs_D2" } |
    Select-Object id,metric,a,b,estimate_a,estimate_b,diff,ci_low,ci_high,p_raw,p_holm |
    Format-Table -AutoSize | Out-String -Width 240
}
```

**실행 확인:** 명령이 두 번 모두 `runs\main_cpu_rule_v1\analysis.md` / `runs\main_cpu_llm_v1\analysis.md` 경로를 출력하면 성공.
`Import-Csv` 오류가 나면 `comparisons.csv`가 UTF-8(BOM)인지 확인(`Get-Content runs\main_cpu_rule_v1\comparisons.csv -TotalCount 2`).

**전달할 것 (셋):**
1. `runs\main_cpu_rule_v1\analysis.md` 파일
2. `runs\main_cpu_llm_v1\analysis.md` 파일
3. 화면에 출력된 비교표 두 벌(그대로 복사·붙여넣기)

→ 이 값으로 `manuscript.md`의 `[[M1-PENDING]]`(Table 7)를 채운다. M2(D1−D2 CI·주 비교)는 2026-12-23 §6.3 Table 8로 반영을 마쳤다.

---

## 블록 2 — (선택 · 심사 보완 시) M3 α 민감도 2점 (0.60, 0.97), 약 2시간 (각 약 59분)

> 이번 투고본은 α 0.90/0.80/0.70 3점만 보고하므로 **지금은 실행하지 않는다**. 더 넓은 α 구간·학습형 VC(예: Seed-VC)·실제 콜 데이터 검증은 향후 연구/심사 보완 항목이다.

```powershell
Set-Location C:\work\open_voice_deid
git fetch origin
git checkout paper/csl-submission
git pull origin paper/csl-submission
$py = ".venv\Scripts\python.exe"

# α = 0.60 (약 59분)
& $py -m voicedeid.run_experiment --config configs\zeroth_s2_cpu.yaml --run-id zeroth_s2_a060 --vc-alpha 0.60

# α = 0.97 (약 59분)
& $py -m voicedeid.run_experiment --config configs\zeroth_s2_cpu.yaml --run-id zeroth_s2_a097 --vc-alpha 0.97

# 검증·독립 재계산 (verify ok:true, "재계산 일치" 기대)
& $py -m voicedeid.verify --run-dir runs\zeroth_s2_a060 --json
& $py -m voicedeid.verify --run-dir runs\zeroth_s2_a097 --json
& $py scripts\recompute_metrics.py --run-dir runs\zeroth_s2_a060
& $py scripts\recompute_metrics.py --run-dir runs\zeroth_s2_a097

# 논문에 넣을 B 조건 행 출력 (EER·CI·U1)
foreach ($r in "zeroth_s2_a060","zeroth_s2_a097") {
  Write-Host ""
  Write-Host "==== $r (condition B) ===="
  Import-Csv "runs\$r\metrics.csv" | Where-Object condition -eq "B" |
    Select-Object condition,l1,r1,o1,u1,s1_ignorant_eer,s1_ignorant_ci_low,s1_ignorant_ci_high,s1_semi_informed_eer,s1_semi_informed_ci_low,s1_semi_informed_ci_high |
    Format-List
}
```

**참고:**
- `zeroth_s2_a060` / `zeroth_s2_a097` 폴더가 이미 있으면 `FileExistsError`가 난다. 이어 하려면 `--resume`을 붙인다(같은 `--vc-alpha`로).
- α=0.97은 지터(±0.08)가 상한 0.97로 잘리고, α=0.60은 하한 0.55로 잘린다(코드 `alpha_min: 0.55`, `alpha_max: 0.97`).
- `verify`의 `--expect-tag main-protocol-v1`는 이 새 run들에 쓰지 않는다(commit이 태그와 달라 실패). 기본 `verify`만 쓴다. `code_hash`는 태그 시점과 같으므로 경고가 없어야 한다.
- A–B cosine과 F0는 `metrics.csv`에 없다(README 기록의 사후 계산 항목). (심사 보완 시) Table 6에 0.60/0.97 행을 추가한다면 우선 EER·CI·U1만 채우고, cosine·F0는 `docs\본실행_기록.md`와 같은 방식의 별도 계산이 필요하다(선택).

**전달할 것 (셋):**
1. 위 `condition B` 출력 두 벌
2. `runs\zeroth_s2_a060\metrics.csv`, `runs\zeroth_s2_a097\metrics.csv` (또는 `report.md`)
3. verify·recompute 결과 화면(간단히 "ok true / 재계산 일치"만 확인해도 됨)

→ 이 값은 향후 연구/심사 보완(revision)에서만 쓴다. 이번 투고본의 Table 6·Figure 3은 α 0.90/0.80/0.70 3점만 사용한다.

---

## 블록 3 — M4 아카이브 생성 + SHA-256 (수 분, 계산 없음)

```powershell
Set-Location C:\work\open_voice_deid
git fetch origin
git checkout paper/csl-submission
git pull origin paper/csl-submission
$py = ".venv\Scripts\python.exe"

# 원음 제외 · manifest/metrics/comparisons/raw/embeddings/analysis 포함 아카이브
& $py scripts\make_archive.py `
  --out dist\open_voice_deid_eval_v1.zip `
  --runs main_cpu_rule_v1 main_cpu_llm_v1 zeroth_s2_a090 zeroth_s2_a080 zeroth_s2_a070

# (선택 · 심사 보완 시) M3를 마쳤으면 아래처럼 두 run을 더한다
#   --runs main_cpu_rule_v1 main_cpu_llm_v1 zeroth_s2_a090 zeroth_s2_a080 zeroth_s2_a070 zeroth_s2_a060 zeroth_s2_a097

# zip 해시 확인
Get-FileHash dist\open_voice_deid_eval_v1.zip -Algorithm SHA256
Get-Content dist\open_voice_deid_eval_v1.zip.sha256
```

**자기검증(선택이지만 권장):**

```powershell
Expand-Archive dist\open_voice_deid_eval_v1.zip -DestinationPath dist\archive_check -Force
& $py -m voicedeid.verify --run-dir dist\archive_check\main_cpu_rule_v1 --json
& $py scripts\recompute_metrics.py --run-dir dist\archive_check\main_cpu_rule_v1
```

**확인할 점:**
- `WARNING: ... analysis.md not found`가 보이면 블록 1을 먼저 실행해야 한다(아카이브는 만들어지지만 analysis.md가 빠진다).
- `WARNING: sensitive pattern: ...`가 보이면 멈추고 해당 파일·문자열을 알려 준다(예: `C:\Users\...` 경로나 이메일이 manifest/report에 들어간 경우).
- 예상 zip 크기: 약 50–90MB(임베딩 벡터 포함). 원음(`*.wav`)은 들어가지 않는다.

**전달할 것 (셋):**
1. `dist\open_voice_deid_eval_v1.zip`
2. `dist\open_voice_deid_eval_v1.zip.sha256` (또는 `Get-FileHash` 출력 한 줄)
3. 자기검증 결과(`verify ok:true`, `재계산 일치`)와 경고 유무

→ zip은 Zenodo(또는 OSF)에 사용자가 직접 올려 DOI를 받는다. DOI를 알려 주면 `manuscript.md` Data availability와 `declarations.md`에 기입한다.
