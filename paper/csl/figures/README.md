# Figures — placeholders and specifications (CSL submission)

No figure files exist yet as of 2026-12-23. Each entry below is the placeholder referenced in
`manuscript.md`; generate the files with the stated data source before final submission. Keep
vector formats (PDF/SVG) for submission and PNG (300 dpi) for previews.

| No. | Suggested file | Content | Data source | Status |
|---|---|---|---|---|
| Figure 1 | `fig1_pipeline.pdf` / `.png` | Pipeline overview: original audio → pipeline ASR (`faster-whisper small`) → detector (rule or rule + `gemma4:26b`) → time-aligned redaction (silence, margins) → optional McAdams VC → evaluation ASR (`large-v3-turbo`) → gold-item matching; lower branch shows D2 (VC → ASR → detect → redact) and oracle S. | Method text §3.1, §4.3 | PLACEHOLDER — not generated |
| Figure 2 | `fig2_l1_r1.pdf` / `.png` | Condition-wise L1 (residual leakage) and R1 (detection recall) for C, D1, D2, D1_LN under rule vs rule + LLM. Grouped bars with 95% CI where available (L1 CI in metrics.csv; LLM−rule Δ CI in Table 4). | Table 4; `runs/main_cpu_rule_v1/metrics.csv`, `runs/main_cpu_llm_v1/metrics.csv` | PLACEHOLDER — not generated |
| Figure 3 | `fig3_alpha.pdf` / `.png` | α sensitivity on Zeroth-Korean: B ignorant and B semi-informed EER (with CI), A baseline lines, U1(B) on a secondary axis, for the three evaluated α values (0.90, 0.80, 0.70). | Table 6; `runs/zeroth_s2_a0{90,80,70}/metrics.csv` | PLACEHOLDER — not generated (3 α points: 0.90, 0.80, 0.70) |
| Figure 4 | `fig4_example.pdf` / `.png` | Residual-leakage example: rule vs LLM transcript for `test_change_v2_p0_004 / C / premium` with the sensitive span highlighted; optionally a second panel for the S-condition partial recovery (`1000`). | Table C1; `raw.jsonl` (llm_calls.jsonl) | PLACEHOLDER — not generated |

Notes:
- Plot only the three measured α points (0.90, 0.80, 0.70); do not extrapolate or reserve space for wider α values (e.g. 0.60, 0.97), which are left to future work/revision.
- All examples must come from synthetic data only (no real call-centre audio or transcript).
- Colour should remain readable in greyscale (line styles/markers as well as colour).
