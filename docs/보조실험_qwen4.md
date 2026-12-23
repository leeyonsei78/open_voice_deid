# qwen4:latest 보조 탐지 실험 기록

## 1. 범위와 사전 확인

- 목적: 기존 `main_cpu_rule_v1`·`main_cpu_llm_v1`의 결과 계산을 변경하지
  않고, 동일한 main 프로토콜의 탐지 LLM만 `qwen4:latest`로 교체하는 보조
  실험이다.
- 기준 코드: `main-protocol-v1` 및 현재 작업의 기존 기준 commit
  `adf75f58d33949d450ce08f48944cbad0e3a2de4`.
- 모든 대본·음성·개인정보 값은 기존과 같이 허구 합성 자료다.
- 2026-12-23 18:50(+09:00) 0번 확인:
  - `ollama ps`: 비어 있음. 실행 중인 다른 모델 없음
  - `nvidia-smi`: RTX 3050, driver `610.88`; LLM 프로세스 없음
  - `docker ps`: 실행 중 컨테이너 없음. Docker Desktop 재기동 후에도 같은 상태
- `ollama list`의 필수 모델:
  - name: `qwen4:latest`
  - ID: `2590105c1e3f` (요구된 ID와 일치)
  - `ollama show`: `56.4B`, `Q4_K_M`, context `1048576`
  - 기본 thinking: `high`; 기본 `draft_num_predict=4` (실험에서는 0으로 비활성화)
  - Ollama: `0.40.25`
  - `/api/show` digest:
    `2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd`
  - blob SHA-256:
    `DAEA797EE6A0390BB39E5326CC8655400D2ADAFF038A9EF663991723546AF1F5`
    (`C:\Users\user\.ollama\models\blobs\sha256-daea797ee6a0...`)

## 2. 실제 API 검증

짧은 호출에서 다음을 실제 `/api/generate` 요청으로 보냈다.

- `think: false` (Qwen4 thinking을 끄는 Ollama API 필드)
- `num_ctx: 8192`, `num_predict: 256`, `draft_num_predict: 0`
- `temperature: 0.0`, `top_p: 1.0`, `seed: 20261218`
- `keep_alive: -1`
- `format`: `items[]`의 `text`·`category`를 요구하는 JSON schema

응답에는 `thinking` 필드가 없고 `<think>`/`<thinking>` 표식도 없었다.
검증 증적은 무시되는 `runs/qwen4_api_validation.json`에 있다.

## 3. 파일럿

파일럿 run은 `pilot_main_cpu_llm_qwen4_v3`이며 설정은 train/test 각 앞 2개
대화, 조건 `C`만 사용했다. 19:15:52~19:21:51(+09:00), 30분 제한 이내에
완료했다. 실행 중 runner를 의도적으로 중지하고 watcher가 60초 뒤
`--resume`으로 1회 재시작하는 것도 시험했다.

| 항목 | 결과 |
|---|---:|
| LLM 호출 | 4 |
| 평균 / 중앙값 / 최대 호출시간 | 10.3199 / 10.2597 / 10.8654초 |
| 입력 토큰 합계 / 평균 | 2,199 / 549.75 |
| prompt eval 시간 합계 / 평균 | 0.9368 / 0.2342초 |
| JSON 실패 | 0 (0.0%) |
| 빈 응답 본문 / 빈 items | 0 / 0 |
| timeout | 0 (0.0%) |
| thinking 응답 | 0 |
| 최대 runner process-tree RAM | 2,091.35 MB |
| 최대 runner process-tree page file | 7,254.11 MB |
| `ollama ps` CPU/GPU | `91%/9% CPU/GPU` |
| 파일럿 C L1 | 0.0938 (95% CI 0.0357–0.1429) |

예시 응답은 다음과 같은 schema-valid JSON이었다.

```json
{"items":[{"text":"홍길동","category":"personal_info"},{"text":"010-1234-5678","category":"personal_info"}]}
```

기존 Gemma main의 C 조건은 L1 `0.0701` (95% CI `0.0433–0.0989`)였으나,
파일럿은 2개 대화뿐인 탐색적 확인이므로 성능 비교나 통계적 결론으로
사용하지 않는다. Gemma main의 216회 호출 평균은 10.3170초, 최대는
42.5512초였다.

파일럿 결과에서 JSON 실패+timeout은 0%로 통과 기준 5% 이하이고, thinking
응답은 0건이다. 기존 Gemma main 총 시간 22,222.35초(약 6.17시간)에
호출 평균시간 비율을 적용하면 약 6.2시간이며, CPU·ASR·임베딩 변동을
포함한 보수적 예상은 약 8시간이다. 따라서 36시간 제한을 통과한다.

## 4. watcher/resume 증적

`runs/pilot_main_cpu_llm_qwen4_v3/monitor.log`와
`run_manifest.json`에 다음이 모두 남아 있다.

- `RESTART_PENDING`: 이전 PID와 checkpoint `raw_records=0`
- `RESTART_STARTED`: 새 PID와 동일 checkpoint
- 재개 runner의 `runner_start` (`resume=true`)
- 10분 운영 기본값의 heartbeat 형식: 최근 30분 LLM 호출 수·평균시간·
  실패율, process-tree RAM/page file, `ollama ps` CPU/GPU 비율

개발/파일럿 동안에만 검증을 빠르게 하려고 watcher 간격을 5초로 지정했다.
본실행은 `scripts/watch_run.ps1` 기본값인 600초(10분), 재시작 최대 3회를
사용한다. 정상 종료는 `run_status=completed`로 구별하며, 비정상 종료가
3회 초과하면 `GAVE_UP`을 기록한다.

## 5. 최종 설정과 timeout

최종 설정 파일은 `configs/main_cpu_llm_qwen4.yaml`이다. main 설정의 데이터,
조건, seed, 평가 계산을 유지하고 모델을 `qwen4:latest`로 지정했다.
`num_ctx=8192`와 JSON schema를 유지하며, Qwen4의 MTP 기본값 4를
`draft_num_predict=0`으로 끈다.

Gemma 기본 timeout `300초`를 유지했다. 파일럿 최대 호출시간
10.8654초는 timeout의 절반인 150초를 넘지 않으므로, 파일럿 최대시간의
3배로 timeout을 조정하지 않았다. 최종 timeout도 `300초`다.

실제 고정 요청은 각 run의 `run_manifest.json`의 `llm_request`에, 호출별
`request_sha256`, `response_sha256`, 옵션, format, duration, retry,
timeout 여부는 `llm_calls.jsonl`에 기록된다. 기존 `manifest.json`도
동일 내용의 호환 사본으로 유지한다.

## 6. 전원·환경 기록 및 복구

파일럿 환경은 `runs/pilot_main_cpu_llm_qwen4_v3/env/`에 저장했다. AC
standby/hibernate timeout은 적용 전부터 모두 `0`이었고, 본실행 전에
다음 명령으로 다시 보장한다.

```powershell
$env:OLLAMA_KEEP_ALIVE = "-1"
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
& .\scripts\capture_env.ps1 -RunDir "runs\main_cpu_llm_qwen4_v1"
```

복구 명령은 기록된 `env/power_*_before.txt`의 AC 값을 분 단위로 사용한다.
이번 기록의 원래 AC 값이 0이므로 복구 명령은 다음과 같다.

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
Remove-Item Env:OLLAMA_KEEP_ALIVE -ErrorAction SilentlyContinue
```

## 7. 본실행 후 hash manifest

본실행이 끝난 뒤에만 아래 명령을 실행해 raw evidence를 동결한다. 실행
전에는 이 파일을 만들지 않는다.

```powershell
$run = "runs\main_cpu_llm_qwen4_v1"
$targets = @(
  "raw.jsonl", "llm_calls.jsonl", "run_manifest.json", "monitor.log"
)
$targets += Get-ChildItem (Join-Path $run "env") -File |
  ForEach-Object { "env\$($_.Name)" }
$targets | ForEach-Object {
  $path = Join-Path $run $_
  if (-not (Test-Path $path)) { throw "missing: $path" }
  $hash = Get-FileHash -Algorithm SHA256 -LiteralPath $path
  "{0}  {1}" -f $hash.Hash.ToLowerInvariant(), $_
} | Set-Content -Encoding utf8 (Join-Path $run "SHA256SUMS.txt")
```

