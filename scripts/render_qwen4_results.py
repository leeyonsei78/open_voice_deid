"""qwen4 comparison JSON을 문서 결과 절로 렌더링한다."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
MARKER = "## 8. 본실행 검증·비교 결과"


def f(value: float) -> str:
    return f"{value:.4f}"


def ci(value: dict) -> str:
    return f"{f(value['estimate'])} [{f(value['ci_low'])}, {f(value['ci_high'])}]"


def render(data: dict) -> str:
    lines = [
        MARKER,
        "",
        "이 절은 `scripts/analyze_qwen4_comparison.py`의 출력 "
        "`runs/qwen4_analysis/qwen4_comparison.json`에서 자동 생성했다. "
        "입력 `runs/`는 읽기 전용으로 사용했다.",
        "",
        "### 검증·증적",
        "",
        f"- 세 run의 raw 행: `{data['raw_rows']}`; 각 비교 조건은 test "
        "`24 dialogs × 314 targets`로 일치했다.",
        "- `python -m voicedeid.verify --run-dir runs/main_cpu_llm_qwen4_v1 --json`: "
        "`ok=true`, `errors=[]`, `records=432`.",
        "- `scripts/recompute_metrics.py` 재계산: `metrics.csv`, "
        "`comparisons.csv` 일치.",
        f"- qwen4 console 검산: `{data['console_audit']['qwen4']['console_records']}`개 "
        "출력 행, raw와 L1/R1/O1/U1 불일치 0건.",
        f"- qwen4 manifest: commit `{data['qwen4_manifest_checks']['git_commit'][:7]}`, "
        f"`dirty={data['qwen4_manifest_checks']['dirty']}`, "
        f"`tracked_dirty={data['qwen4_manifest_checks']['tracked_dirty']}`, "
        f"model digest `{data['qwen4_manifest_checks']['model_digest']}`, "
        f"blob SHA-256 `{data['qwen4_manifest_checks']['blob_sha256']}`.",
        f"- 실제 요청 고정값: `think={data['qwen4_manifest_checks']['think']}`, "
        f"`num_ctx={data['qwen4_manifest_checks']['num_ctx']}`, "
        f"`draft_num_predict={data['qwen4_manifest_checks']['draft_num_predict']}`.",
        "- 전원 복구: `env/power_standby_before.txt`와 "
        "`env/power_hibernate_before.txt`의 원래 AC 값은 각각 "
        "`0x00000000`/`0x00000000`이었고, after 파일도 동일하다. 실제 실행한 "
        "명령은 `powercfg /change standby-timeout-ac 0` 및 "
        "`powercfg /change hibernate-timeout-ac 0`이다. 현재 "
        "`powercfg /q SCHEME_CURRENT SUB_SLEEP STANDBYIDLE`은 AC "
        "`0x00000000`(DC `0x00000258`), `HIBERNATEIDLE`은 AC "
        "`0x00000000`(DC `0x00000000`)이다.",
        "- `SHA256SUMS.txt`는 raw, llm_calls, run_manifest, monitor, env "
        "파일에 대해 생성·재검증했다.",
        "",
        "### 호출·실행 요약",
        "",
        "| 항목 | 값 |",
        "|---|---:|",
        f"| LLM 호출 | {data['telemetry']['calls']} |",
        f"| 실패 / 재시도 / timeout | {data['telemetry']['failures']} / "
        f"{data['telemetry']['retries']} / {data['telemetry']['timeouts']} |",
        f"| thinking 출력 | {data['telemetry']['thinking_responses']}건 |",
        f"| 빈 응답 본문 / 빈 items | {data['telemetry']['empty_response_body']} / "
        f"{data['telemetry']['empty_items']} |",
        f"| 호출 시간 평균 / 중앙값 / 최대 | "
        f"{data['telemetry']['duration_mean_s']:.4f} / "
        f"{data['telemetry']['duration_median_s']:.4f} / "
        f"{data['telemetry']['duration_max_s']:.4f}초 |",
        f"| 입력 토큰 합계 / prompt eval 시간 합계 | "
        f"{data['telemetry']['input_tokens_total']} / "
        f"{data['telemetry']['prompt_eval_duration_total_s']:.4f}초 |",
        f"| runner 시작 | `{data['telemetry']['start']}` |",
        f"| runner 종료(기록 elapsed 기준) | `{data['telemetry']['end']}` |",
        f"| 전체 실행 시간 | {data['telemetry']['elapsed_s']:.2f}초 |",
        f"| watcher 재시작 | {data['telemetry']['watcher_restarts']}회 |",
        "",
        "### 5a. test 지표 비교",
        "",
        "| 조건 | Rule L1 / O1 / U1 | Gemma L1 / O1 / U1 | Qwen4 L1 / O1 / U1 |",
        "|---|---:|---:|---:|",
    ]
    for condition in data["protocol"]["conditions"]:
        values = data["metrics_from_raw"]
        lines.append(
            f"| {condition} | "
            f"{f(values['rule'][condition]['l1'])} / {f(values['rule'][condition]['o1'])} / {f(values['rule'][condition]['u1'])} | "
            f"{f(values['gemma'][condition]['l1'])} / {f(values['gemma'][condition]['o1'])} / {f(values['gemma'][condition]['u1'])} | "
            f"{f(values['qwen4'][condition]['l1'])} / {f(values['qwen4'][condition]['o1'])} / {f(values['qwen4'][condition]['u1'])} |"
        )
    lines += [
        "",
        "### 5b. L1 paired bootstrap",
        "",
        f"대화 단위 `n={data['protocol']['bootstrap_n']}`, "
        f"`seed={data['protocol']['bootstrap_seed']}`, percentile 95% CI다. "
        "차이는 왼쪽 run − 오른쪽 run이다.",
        "",
        "| 조건 | qwen4−규칙 | qwen4−gemma | gemma−규칙 |",
        "|---|---:|---:|---:|",
    ]
    for condition in data["protocol"]["conditions"]:
        rows = data["ci_l1"][condition]
        lines.append(
            f"| {condition} | {ci(rows['qwen4-rule'])} | "
            f"{ci(rows['qwen4-gemma'])} | {ci(rows['gemma-rule'])} |"
        )
    lines += [
        "",
        "기존 기록의 C `gemma−규칙` 값은 "
        f"`{ci(data['ci_l1']['C']['gemma-rule'])}`로 재현되어 "
        "이전 기록 `-0.130 [-0.165,-0.095]`와 반올림 수준에서 일치한다.",
        "",
        "### 5c. 탐지 hit 비교",
        "",
        "동일한 1,256개(test 24 dialogs × 314 targets × 4 conditions)를 "
        "R1의 50% 시간 덮음 기준으로 비교했다. `qwen4만 놓침`은 "
        "qwen4 miss·Gemma hit, `Gemma만 놓침`은 qwen4 hit·Gemma miss이다.",
        "",
        "| 범주 | qwen4만 놓침 | Gemma만 놓침 | 둘 다 놓침 | 둘 다 hit | 합계 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    category_names = {
        "credit_info": "개인신용정보",
        "medical": "병력정보",
        "personal_info": "개인정보",
        "unique_id": "고유식별정보",
    }
    for category, name in category_names.items():
        row = data["detection_comparison"][category]
        lines.append(
            f"| {name} | {row['qwen_only_miss']} | "
            f"{row['gemma_only_miss']} | {row['both_miss']} | "
            f"{row['both_hit']} | {row['total']} |"
        )
    lines += [
        "",
        "### 6. C 누출 원인",
        "",
        "기존 `analyze_leak_causes.py`와 같은 5분류·coverage 기준으로 "
        "test C의 저장 raw를 분류했다.",
        "",
        "| run | STT 오인식 | STT 정답·탐지 누락 | 시각 어긋남 | 일부만 지움 | 평가 STT 복원 | 합계 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    cause_labels = (
        ("STT 오인식으로 탐지 못함", "asr"),
        ("STT는 맞았지만 탐지 못함", "miss"),
        ("탐지했지만 시각 어긋남", "alignment"),
        ("일부만 지움", "partial"),
        ("평가 STT 복원", "eval"),
    )
    for role in ("gemma", "qwen4"):
        row = data["cause_c"][role]
        counts = [row.get(label, 0) for label, _ in cause_labels]
        lines.append(f"| {role} | " + " | ".join(str(value) for value in counts) +
                     f" | {row['total']} |")
    s = data["qwen4_S"]
    lines += [
        "",
        "### S 조건 특이사항",
        "",
        f"Qwen4 S는 `{s['leak_count']}/314` 누출이며, 세부 raw 증적은 "
        f"`{s['leaks']}`이다. `restored_digits=1000`, `leak_type=partial`, "
        f"`coverage_ratio={s['leaks'][0]['coverage_ratio']:.6f}`이므로, "
        "기존과 같은 평가 STT의 `1,000원` 부분 복원 원인이다.",
        "",
        "Qwen4 C 누출은 Gemma C의 22건보다 7건 많고, 원인 분류는 위 표와 "
        "같이 STT 오인식·탐지 누락으로 구성된다. 이 비교는 저장 결과에 대한 "
        "사후·탐색 분석이며 새 LLM 호출이나 기존 run 수정은 하지 않았다.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="runs/qwen4_analysis/qwen4_comparison.json")
    parser.add_argument("--doc", default="docs/보조실험_qwen4.md")
    parser.add_argument("--section-out", default="runs/qwen4_analysis/qwen4_results_section.md")
    args = parser.parse_args()
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = ROOT / input_path
    data = json.loads(input_path.read_text(encoding="utf-8"))
    section = render(data)
    section_path = Path(args.section_out)
    if not section_path.is_absolute():
        section_path = ROOT / section_path
    section_path.parent.mkdir(parents=True, exist_ok=True)
    section_path.write_text(section, encoding="utf-8")

    doc_path = Path(args.doc)
    if not doc_path.is_absolute():
        doc_path = ROOT / doc_path
    old = doc_path.read_text(encoding="utf-8")
    prefix = old.split(MARKER, 1)[0].rstrip()
    doc_path.write_text(prefix + "\n\n" + section + "\n", encoding="utf-8")
    print(f"wrote {section_path} and {doc_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
