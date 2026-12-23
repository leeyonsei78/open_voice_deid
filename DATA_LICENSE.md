# Data and evaluation-record licence (proposed)

> Status: **proposal for author confirmation** (written 2026-12-23, before the CSL submission).
> The author decides the final licence before the archive is deposited or published.

This repository contains three kinds of material, licensed separately.

## 1. Source code

`voicedeid/`, `scripts/`, `tests/`, `configs/` — **MIT License**, see [`LICENSE`](LICENSE).

## 2. Synthetic data and evaluation records

The following are released under **Creative Commons Attribution 4.0 International
(CC BY 4.0, https://creativecommons.org/licenses/by/4.0/)**:

- the 100 % fictional insurance-call scripts generated deterministically by
  `voicedeid/scripts_gen.py` (seed `20261218`);
- the evaluation records of the main runs (`manifest.json`, `config_resolved.json`,
  `metrics.csv`, `comparisons.csv`, `raw.jsonl`, `embeddings.jsonl`, `report.md`,
  `analysis.md`, `llm_calls.jsonl`) assembled by `scripts/make_archive.py`;
- tables and figures derived from those records.

The synthetic scripts contain only fictional names, numbers, addresses and amounts and
contain no real customer or counsellor personal data. The repository does **not**
redistribute any audio waveform (`*.wav`) or TTS cache.

## 3. Third-party data and tools (not redistributed)

- **Zeroth-Korean (OpenSLR 40, https://openslr.org/40)** is released under CC BY 4.0.
  Its audio is not redistributed in this repository or in the archive; only
  derived evaluation records (ASR transcripts and embedding vectors of those
  utterances) are included, with this attribution.
- **edge-tts** (LGPL-3.0 package metadata, separate service terms), **faster-whisper**
  (MIT), **SpeechBrain** (Apache-2.0), **Ollama** and the local `gemma4:26b` model are
  used through their own packages/weights and are not redistributed here.
- Korean statutes and guidance cited in the paper are public legal documents.
