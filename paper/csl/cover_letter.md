# Cover letter

**To:** The Editor-in-Chief
*Computer Speech & Language* (Elsevier)

**Date:** 23 December 2026

**Subject:** Submission of the manuscript *"Redact, Then Convert: A Reproducible Evaluation of Combined Content Redaction and Voice Conversion for De-identifying Korean Insurance Call Recordings"*

Dear Editor-in-Chief,

I am pleased to submit the above manuscript for consideration as a full-length research article in *Computer Speech & Language*. The manuscript addresses spoken-language processing: it evaluates a pipeline that transcribes Korean insurance call recordings, detects sensitive spans, removes the corresponding waveform segments, and converts the remaining voice, measuring what remains recoverable in both content and speaker identity.

**Summary.** Call-centre recordings of insurance consultations carry two identity channels — what is said and how it is said. The manuscript reports a paired-condition evaluation of content redaction combined with lightweight McAdams LPC voice conversion on 54 fully fictional Korean insurance dialogues (30 train / 24 test; 314 gold test items) and on 114 real speakers from Zeroth-Korean. Eight conditions vary redaction, conversion, operation order (redact-then-convert vs convert-then-redact), oracle spans and length normalisation. Adding a local `gemma4:26b` detector to a rule-based detector lowers residual content leakage (L1) from 19.1–21.0% to 7.0–10.2% and raises detection recall (R1) from 75.5–77.7% to 89.8–93.0%, at a cost of +1.4–2.1 percentage points of over-redaction and +1.3–2.9 points of non-target character error; 153 target units are rescued versus 3 harmed across 216 LLM calls with zero failures (mean 10.3 s). McAdams conversion at α = 0.90 raises speaker EER only from 0.0% to 3.5% (ignorant) and from 2.0% to 5.3% (semi-informed); α = 0.70 yields 7.9%/8.7% while raising non-target CER from 0.063 to 0.114. Even oracle redaction leaves 1/314 items partially recoverable. The results indicate a reduction of residual leakage and re-identification risk, not anonymisation.

**Why *Computer Speech & Language*.** The journal has published recent work on speaker anonymisation and voice privacy (including the VoicePrivacy 2026 system paper, privacy attacks against voice anonymisation, and privacy–utility trade-offs in spoken conversation analysis). The present manuscript contributes a reproducible, paired-condition evaluation for a language and domain not covered by those studies — Korean insurance calls — with a statutory taxonomy, an explicit ordering test, a quantitative leak-cause decomposition, and hash-sealed evaluation records. All numbers can be verified and recomputed from the archived artifacts. I hope this combination of spoken-language engineering and transparent measurement fits the journal's scope and readership.

**Companion work.** A related manuscript by the same author (text-level pseudonymisation of Korean STT transcripts) is under review at *Expert Systems with Applications*. The present manuscript differs in modality (audio waveform), task (destructive redaction of sensitive spans combined with voice conversion), data, metrics (residual leakage, over-redaction, and speaker-verification EER), and shares no data, code, figures, or numerical results with it. It is cited only for the legal-taxonomy motivation.

**Declarations.** The manuscript is original, has not been published elsewhere, and is not under consideration by another journal. It is single-authored; I have approved the submitted version. The author declares no competing interests. The study used only synthetic and public data (Zeroth-Korean, CC BY 4.0; not redistributed); no new human-subject data were collected. During preparation, Anthropic Claude was used for drafting, language editing and code review, as declared in the manuscript. A generative-AI declaration is included. Evaluation records and code will be available as described in the Data availability statement.

I am not aware of any conflict of interest that would prevent an impartial review. Suggested reviewers can be provided on request. Thank you for considering this submission.

Sincerely,

Jongjae Lee
Independent Researcher, Seoul, Republic of Korea
ORCID: 0009-0001-2693-1482
E-mail: leeyonsei78@gmail.com
