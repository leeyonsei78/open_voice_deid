# Declarations (CSL submission package)

These statements are kept in sync with the declarations at the end of `manuscript.md`.

## CRediT authorship contribution statement

**Jongjae Lee:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Writing – review & editing, Visualization, Project administration.

## Declaration of competing interest

The author declares that he has no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

> Author decision pending: whether to add a transparency sentence, e.g. "The author is employed in the privacy and legal function of an insurance company; this study used only synthetic data and public data and no employer data or resources." Recommended: include it — it is transparent and does not create a competing interest. The manuscript currently carries the standard declaration sentence only.

## Funding

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

## Data availability

The code, configuration files and the deterministic synthetic-data generator are available at https://github.com/leeyonsei78/open_voice_deid (branch `paper/csl-submission`; protocol tag `main-protocol-v1`, commit `8cb37a9f99d425b977bfa5b61e352c64c6501b5b`). Synthetic dialogues are regenerated exactly from seed `20261218`. Zeroth-Korean (OpenSLR 40, https://openslr.org/40) is released under CC BY 4.0 and is not redistributed here; the audio is obtained from the original source. Evaluation records (manifests, metrics, comparisons, raw items, embeddings and analysis reports, excluding audio) are archived as `open_voice_deid_eval_v1.zip` (47 files across the five runs; SHA-256 `a6fb1cd8b386933869eff7a48e79e3ff973c95e4f576be69abac41660fb77b48`). After extraction, `voicedeid.verify` on `main_cpu_rule_v1` returned `ok: true` (432 records; no errors or warnings), and the independent recomputation matched `metrics.csv` and `comparisons.csv`. The archive is available from the corresponding author on reasonable request and will be deposited in a public repository with a persistent DOI upon acceptance. No new audio recordings were collected and no human participants were recruited.

## Declaration of generative AI and AI-assisted technologies in the writing process

During the preparation of this work the author used Anthropic Claude to assist with drafting, language editing and code review. After using this tool/service, the author reviewed and edited the content as needed and takes full responsibility for the content of the publication.

## Acknowledgements

None.
