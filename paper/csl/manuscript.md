# Redact, Then Convert: A Reproducible Evaluation of Combined Content Redaction and Voice Conversion for De-identifying Korean Insurance Call Recordings

**Jongjae Lee**

Independent Researcher, Seoul, Republic of Korea

ORCID: 0009-0001-2693-1482

Corresponding author. E-mail address: privat@naver.com

---

*Highlights are provided as a separate file (`highlights.md`, 5 bullets, each ≤ 85 characters).*

---

## Abstract

Call-centre recordings of insurance consultations expose two kinds of identity: what is said (names, identifiers, policy amounts, medical history) and how it is said (voice identity). We evaluate a paired-condition pipeline that combines time-aligned audio redaction of legally defined sensitive spans with lightweight McAdams LPC voice conversion, using 54 fully fictional Korean insurance dialogues (30 train, 24 test; 314 gold items) and 114 real speakers from Zeroth-Korean. Eight conditions vary redaction, conversion, operation order, oracle spans and length normalisation. Residual content leakage (L1), detection recall (R1), over-redaction (O1) and non-target character error (U1) are estimated with dialogue-level bootstrap 95% confidence intervals; speaker equal error rate (S1) with speaker-level intervals. Adding a local `gemma4:26b` detector to a rule-based detector lowers L1 from 19.1–21.0% to 7.0–10.2% (difference −0.107 to −0.130) and raises R1 from 75.5–77.7% to 89.8–93.0%, at a cost of +1.4–2.1 percentage points over-redaction and +1.3–2.9 points non-target CER; 153 target units are rescued versus 3 harmed, with 216 LLM calls and zero failures (mean 10.3 s). The paired bootstrap D1 − D2 difference in residual leakage is small, with 95% CIs including zero in both runs. McAdams conversion at α = 0.90 raises speaker EER only from 0.0% to 3.5% (ignorant) and from 2.0% to 5.3% (semi-informed); α = 0.70 yields 7.9%/8.7% but raises U1 from 0.063 to 0.114. Even oracle redaction leaves 1/314 items partially recoverable. Results indicate a reduction of residual leakage and re-identification risk, not anonymisation. All runs are hash-sealed, verified and independently recomputed.

**Keywords:** Voice de-identification; Audio redaction; Voice conversion; Speaker anonymisation; Speech privacy; Korean insurance call recordings

> **Companion-work note.** A related manuscript by the same author (text-level pseudonymisation of Korean STT transcripts) is under review at *Expert Systems with Applications*. The present manuscript differs in modality (audio waveform), task (destructive redaction of sensitive spans combined with voice conversion), data, metrics (residual leakage, over-redaction, and speaker-verification EER), and shares no data, code, figures, or numerical results with it. It is cited only for the legal-taxonomy motivation.

---

## 1. Introduction

Insurance companies record telephone consultations for claim handling, contract servicing and dispute resolution. Such recordings carry two distinct identity channels. The first is *content*: what the caller and the counsellor say, including names, resident registration numbers, telephone numbers, addresses, workplaces, family relations, card and account numbers, insurance premiums, payouts, income and loan amounts, and disease, surgery, medication and test information. The second is *voice*: how the utterance sounds, from which a speaker-recognition system can link a recording to an enrolled speaker even when the words themselves are ordinary. De-identifying a spoken dialogue therefore requires measures against both channels, and a measurement design that shows how much risk remains after each measure.

Korean law gives concrete names to the content categories. The Personal Information Protection Act (PIPA) defines personal information as information that, alone or combined with other information, makes a specific individual identifiable [1], and treats information concerning health as sensitive information (Article 23) [1]. Unique identifiers such as the resident registration number are defined in Article 19 of the Enforcement Decree [2]. Insurance contract and claim information — including the type, period and premium of an insurance product, and the claim and payment of insurance proceeds — is credit information under Article 2(1-3)(d) of the Credit Information Use and Protection Act [3], while disease and injury information of an insured person is separately governed by Article 33(2) of the same Act. PIPA Article 28-2 permits pseudonymised processing for statistical, scientific-research and public-interest archival purposes without consent, and Article 28-5 prohibits processing pseudonymised information for the purpose of identifying a specific individual [1]. The Personal Information Protection Commission's guidelines (March 2026) list customer and counsellor voices among the objects of pseudonymisation and observe that speech is identifying in both content and voice [4]. These provisions turn into two technical questions: whether a protected item can still be recovered from the processed audio (*residual content leakage*), and whether the speaker can still be linked to the processed audio (*re-identification risk*).

Prior research has treated the two questions largely in separate communities. Speaker-anonymisation research, organised around the VoicePrivacy challenges, builds neural or signal-processing systems that convert a speaker's voice into a pseudo-speaker and evaluates them with attacker models of increasing strength [5–9]. Content-redaction research, from audio de-identification as named-entity recognition [10] and obfuscation of named entities in speech [11] to LLM-powered clinical redaction [12] and live call-centre masking [13], detects sensitive spans in transcripts and removes or replaces the corresponding audio. Combined pipelines exist and date back at least to Speech Sanitizer [14]; they have recently been extended with prompt-based dual anonymisation [15], task-adaptive clinical anonymisation with audio redaction [16], streaming cascades [17], utility-preserved content replacement [18] and acoustic-token admixture [19]. What remains thin is evidence on four points: (i) Korean insurance calls and the Korean statutory taxonomy; (ii) a paired comparison of the *order* in which redaction and conversion are applied; (iii) a quantitative decomposition of *why* residual content leaks after redaction; and (iv) a reproducible evaluation package in which protocol, code, model provenance and numbers can be recomputed and checked. Each combined pipeline in the literature applies one order, and our search found no study that compares both orders on the same utterances.

This paper addresses these gaps with a paired-condition evaluation of a pipeline that (1) transcribes with a fast pipeline ASR, (2) detects sensitive spans with a rule/lexicon detector and, optionally, a local large language model (LLM), (3) removes the time-aligned spans from the waveform, and (4) converts the remaining voice with a lightweight McAdams LPC warping transformation. Four research questions guide the study:

- **RQ1.** How much residual content leakage remains when content redaction alone, voice conversion alone, and the two combined are applied to the same utterances?
- **RQ2.** Does an LLM-augmented detector reduce residual leakage relative to a rule-based detector, and at what over-redaction and utility cost?
- **RQ3.** Does the order of redaction and conversion — redact-then-convert (D1) versus convert-then-redact (D2) — change leakage, detection and utility, and what are the causes of residual leaks (E1)?
- **RQ4.** How much speaker-verification risk remains after conversion, and how does the conversion strength α move the privacy–utility trade-off?

The contributions are fourfold.

- **C1 — Paired conditions and the ordering effect.** The same utterances are processed under eight conditions: identity (A), voice conversion only (B), redaction only (C), redact-then-convert (D1), convert-then-redact (D2), oracle redaction (S), and length-normalised variants (D1_LN, S_LN), with residual leakage (L1), detection recall (R1), over-redaction (O1), non-target character error (U1) and speaker EER (S1) measured on each. To our knowledge this is the first evaluation that quantifies the D1–D2 ordering effect for Korean insurance calls.
- **C2 — LLM-augmented detection: effect and cost.** A local `gemma4:26b` model, used as an additional span detector on top of the rule detector, lowers L1 from about 20% to 7–10% (Δ −0.107 to −0.130) and raises R1 from 76–78% to 90–93%, at a cost of +1.4–2.1 percentage points of O1 and +1.3–2.9 points of U1. At the target-unit level it rescues 153 units that the rule detector leaves behind while worsening 3, with 216 calls, zero failures and a mean latency of 10.3 s per call.
- **C3 — A statutory Korean taxonomy and leak-cause decomposition.** The four categories follow statutory terms — personal information (PIPA Art. 2), unique identifiers (Enforcement Decree Art. 19), credit information including insurance premiums and payouts (Credit Information Act Art. 2(1-3)(d)), and medical history (PIPA Art. 23; Credit Information Act Art. 33(2)) — and cover both digit-written and Korean-verbal numerals ("공일공…", "삼백오십만 원"), partial leakage of number and amount items, and a four-way cause classification of every residual leak (asr_error, detection_miss, time_alignment_error, other).
- **C4 — A hash-sealed reproducibility testbed.** Two data axes — 54 synthetic dialogues and 114 real speakers from Zeroth-Korean (CC BY 4.0) — are processed under a frozen protocol (`main-protocol-v1`, commit `8cb37a9`), with manifest-recorded protocol and code hashes, model provenance (including the Ollama model digest), a non-modifying verifier and an independent recomputation of every reported table. All interpretations describe a *reduction* of residual leakage and re-identification risk, not a guarantee of anonymisation.

The rest of the paper is organised as follows. Section 2 reviews related work and the Korean legal background. Section 3 formulates the task, taxonomy and metrics. Section 4 describes the reproducible testbed and Section 5 the experimental setup. Section 6 reports results, Section 7 discusses them, Section 8 lists threats to validity and limitations, and Section 9 concludes. Appendices A–C give the detailed taxonomy and legal mapping, the artifact inventory, and a synthetic dialogue example with the LLM prompt.

---

## 2. Related Work and Legal Background

### 2.1 Speaker anonymisation and the VoicePrivacy challenges

The VoicePrivacy initiative has defined a common task, evaluation plan and attacker model for speaker anonymisation since 2020. The first challenge established the now-standard metrics — equal error rate (EER) of an automatic speaker verifier against anonymised speech, and word error rate (WER) of an ASR system as a utility measure — and compared signal-processing and neural baselines [5]. The 2022 challenge added stronger attackers and neural systems [6], the 2024 plan extended the evaluation to new data and conditions [7], and the third edition (2026) emphasises preservation of emotional expressiveness and linguistic content [8, 9]. The First VoicePrivacy Attacker Challenge collected privacy attacks against anonymisation systems and documented how attacker knowledge changes their success [20].

Methods in this line are mostly system-building. Pseudo-speaker distribution learning [21], serial disentanglement for multilingual anonymisation (MUSA) [22], singular-value-transformation-based anonymisation [23], voice-conversion-based anonymisation with multi-target speaker-voice fusion [24], asynchronous anonymisation [25, 26] and adversarial perturbation for real-time speech-privacy protection [27] all aim at stronger privacy–utility trade-offs. Evaluations also cover multi-speaker settings [28], linkability and dispersion [29], emotion preservation [30] and downstream diagnostic use [31]. Spoofed speech from unknown voice conversion has also been studied as a verification problem in this journal's scope [32], as has voice-mimicry assessment with augmented speaker embeddings [33]. In contrast, the McAdams coefficient approach is a lightweight signal-processing alternative that warps the LPC spectral envelope by raising the LPC coefficients to successive powers of α [34]. Its signal-processing nature makes it language-independent, which is why it remains a baseline in the challenge (B2) and is attractive when a domain has no in-language neural anonymisation resources. We use a self-implemented LPC-warping version of McAdams as a deliberately light baseline and interpret its EER as a measured limit, not as a competitive anonymisation system.

### 2.2 Content redaction in speech

Content-level de-identification of speech is usually framed as a pipeline: transcribe, detect sensitive spans, map the spans back to time, and remove or replace the audio. Cohn et al. formulated audio de-identification as a new entity-recognition task on Switchboard [10]. Preiss proposed obfuscation of named entities in speech by replacing them with speech-cloned alternatives [11], and Williams et al. compared content-masking techniques [35]. In operational settings, Trustera performs live call-centre PII detection and beep masking, listing ASR errors, word-to-digit normalisation, hesitations and interruptions as sources of residual leakage [13]. RedactOR extends clinical text de-identification with an audio de-identification stage that uses ASR timestamps, token-boundary margins and voice-activity information to silence unlinked speech segments, reporting an improvement of about ten percentage points in recall in the second stage [12]. On the output side of privacy, ASR membership-inference auditing has shown that transcript-level properties can themselves leak training-data information [36]. These studies are qualitative about failure causes; none decomposes residual leakage into causes with counts and confidence intervals as we do with E1.

Korean studies are fewer. Kim et al. compared six speech de-identification models with broadcast voice modulation techniques, including McAdams-style warping, using human evaluation and EER [37]. Oh et al. proposed a framework to verify the re-identifiability of anonymised voice data and to select anonymisation parameters [38]. Kim et al. built a Korean speech privacy system that pairs Faster Whisper timestamps with a lightweight KoELECTRA named-entity recogniser and masks the corresponding segments on a Raspberry Pi 5, without speaker anonymisation [39]. None of these studies evaluates the combined content-and-speaker pipeline on Korean insurance calls.

### 2.3 Combining content and speaker privacy

Speech Sanitizer detected sensitive keywords by dynamic time warping and replaced them while transforming the voiceprint, reporting an 83.7% reduction in speaker-identification probability with at most 19.1% ASR accuracy loss [14]. Recent work multiplies the combinations. SecureSpeech uses NER and LLM-based content replacement followed by text-to-speech with a controlled speaker identity [15]. CASA anonymises the voiceprint and uses a local LLM to locate sensitive spans for noise-based audio redaction in Chinese clinical hotline speech [16]. A streaming cascade combines ASR, NLP-based PII removal and TTS, reporting about 717 ms utterance-onset latency and PII F1 of 69% [17]. Xiao et al. separate content anonymisation (generative speech editing of PII) from speaker anonymisation (flow-matching) and find that neither alone suffices [18]. Golmakani et al. mix encoder-derived and phoneme-conditioned tokens to anonymise speaker and content jointly, with NER-triggered segment replacement [19]. Pohlhausen et al. quantify the privacy–utility trade-off of conversation analysis on everyday speech [40].

These studies confirm that combining content and speaker protection is established. Our positioning differs in what is measured rather than in whether combination is used: we hold the pipeline fixed across paired conditions, compare two orders of operations, report the effect of length-normalised redaction, decompose residual leaks by cause, and seal the protocol and artifacts for recomputation. Our scope is intentionally small and synthetic-first; the aim is a transparent measurement baseline for the Korean insurance domain rather than a state-of-the-art anonymisation system.

### 2.4 Korean legal background and its translation into metrics

PIPA Article 2 defines personal information broadly; a voice recording is personal information when it can identify a speaker, and the Commission's 2024 briefing stated that a voice is normally personal information unless it is fully de-identified through frequency transformation. Article 23 treats health information as sensitive; the Enforcement Decree's Article 19 lists resident registration, passport, driver's licence and foreigner registration numbers as unique identifiers [1, 2]. Article 28-2 provides a special basis for pseudonymised processing for scientific research, and Article 28-5 forbids processing pseudonymised information for the purpose of identifying a specific individual [1]. The March 2026 guidelines list customer and counsellor voices (timbre, accent, pronunciation) as pseudonymisation objects, and clarify that the pseudonymisation special basis cannot itself serve as a basis for collecting personal information [4]. The guidelines also note that resident registration numbers cannot be pseudonymised under the special basis without a separate legal ground because of Article 24-2.

For insurers, the Credit Information Use and Protection Act is equally relevant. Article 2(1-3)(d) brings insurance contract information — product type, period and premium — and claim and payment information into credit information [3]. Article 33(2) requires consent when an insurer collects or uses disease and injury information of an insured person, a provision that the Financial Services Commission interpreted in 2023 as still applicable to insurance companies; the prior review prepared for this study (December 2026) did not find a resolution of whether pseudonymisation removes that obligation. For a technical study this means two things: first, a redaction taxonomy should use the statutory terms rather than informal labels; second, a pipeline that removes content and modifies voice can be evaluated by how much *identifying information remains recoverable*, without claiming legal compliance. We therefore report L1 (residual content leakage) and S1 (speaker EER) as risk-reduction quantities, and we explicitly avoid the word "anonymisation guarantee".

### 2.5 Boundary with text-level pseudonymisation

A companion manuscript by the same author, under review at *Expert Systems with Applications*, studies text-level pseudonymisation of Korean STT transcripts with a pseudonym vault and cascade detectors. The two works share no data, code, numbers, tables or figures. Text-level pseudonymisation keeps a consistent substitute for an identifying item and is reversible by design; the audio-level task studied here removes the sensitive wave segment irreversibly and separately modifies voice identity. The metrics also differ: span precision/recall and linkage metrics versus waveform residual leakage, over-redaction, non-target CER and speaker EER on real read speech. The companion work is referenced only for the shared legal-taxonomy motivation and is not cited as a result source.

---

## 3. Task Formulation and Taxonomy

### 3.1 Dialogue, sensitive items and conditions

A dialogue *d* consists of alternating turns with speakers, text and time boundaries, and a set of *gold items* *g* ∈ *G(d)*. Each gold item has a category *c*, a subtype *s*, the surface string in the script, its canonical form (normalised digits for numbers and amounts), and the time interval [t_start, t_end) in the audio. For the synthetic main experiment a dialogue has on average about 13 gold items; over the 24 test dialogues there are 314 gold items.

A condition is a composition of four operators:

- **ASR<sub>p</sub>** — pipeline transcription with faster-whisper `small` (CPU, int8, beam 5, language ko, VAD on; word timestamps);
- **Detect** — a rule/lexicon detector *R* or the union *R* ∪ *L* with a local LLM detector *L*;
- **Redact** — zeroing (silence) time intervals derived from detected spans, with 5 ms fade, 0.02 s merge gap and 0.12 s base margin (0.08 s extra for low-confidence words); the length-normalised variant extends number and amount intervals to at least 1.5 s and centres the original interval;
- **VC<sub>α</sub>** — McAdams LPC warping with order 16, frame 512, hop 128, α = 0.90 by default and per-utterance jitter 0.08 clipped to [0.55, 0.97], applied per turn.

The eight evaluated conditions are listed in Table 2. In D1, the original audio is transcribed, redacted and then converted; in D2, the audio is converted first, then re-transcribed and the sensitive spans are detected on the converted audio and removed. D2 therefore also captures the effect of voice conversion on ASR and detection boundaries. S removes the gold intervals themselves (oracle detection) and represents the limit of the pipeline when detection is perfect; S_LN additionally applies length normalisation. D2_LN exists in the protocol schema but was not executed in the main runs and is therefore outside the reported results.

Every processed audio is transcribed by an *evaluation* ASR, faster-whisper `large-v3-turbo` (CPU, int8, beam 5, VAD off), which is a different model from the pipeline ASR. Item recovery is judged in the evaluation transcript within the gold interval ±1.2 s.

### 3.2 Taxonomy

Table 1 lists the four categories, their statutory basis and the subtype labels used in the evaluated gold items. Two design decisions go beyond a plain entity list. First, numeric items are recognised in both digit form and Korean verbal-numeral form ("공일공에 일이삼사오육칠팔" for a phone number, "삼백오십만 원" for a payout, "팔만 오천 원" for a premium). An amount expression is assigned to premium, payout or other amount according to a context trigger within the same sentence and within ±30 characters: 보험료/납입 for premium, 보험금/해지환급금/환급금/청구액/수령액/지급액/보장금액 for payout, and 월급/연봉/소득/급여/수입/대출/연체/갚 for other amounts; a bare amount without a trigger defaults to amount with confidence 0.72. Second, for number and amount subtypes, a *partial* recovery counts as a leak. A leak is full when the canonical digit string or amount value is recovered exactly; it is partial when the longest common substring of digits reaches a length-dependent threshold (for values of at least eight digits, max(3, ⌈0.3 n⌉); for shorter values, at least two digits, with ⌈0.5 n⌉ for identifiers and ⌈0.4 n⌉ for amounts).

**Table 1.** Statutory taxonomy of de-identification targets and subtype labels in the evaluated gold items.

| Category | Statutory basis | Subtype labels | Numeric form |
|---|---|---|---|
| Personal information (개인정보) | PIPA Art. 2 | name, phone, address, workplace, family, rare_event, rare_event_open | phone: digit or verbal numeral |
| Unique identifier (고유식별정보) | PIPA Enforcement Decree Art. 19 | rrn | resident registration number (13 digits), digit or verbal numeral |
| Credit information (개인신용정보) | Credit Information Act Art. 2(1-3)(d) (insurance contract, premium, claim and payment information) | card, account, premium, payout, amount, loan | card, account, premium, payout, amount: digit or verbal numeral |
| Medical history (병력정보) | PIPA Art. 23 (health); Credit Information Act Art. 33(2) (disease and injury) | disease, surgery, medication, test | — |

*Note.* Subtype labels are the values recorded in the gold items of the test split (18 distinct labels). `rare_event_open` and `rare_event` are two variants of the same rare-event context; the schema also defines credit labels such as `card_debt` that did not occur in the test gold items. The list is deliberately mapped to statutory terms: the word "sensitive information" is reserved for PIPA Art. 23 health information and is not used as a category name.

### 3.3 Metrics

Let *G* be the set of gold items in the test split. All metrics are computed per dialogue and then aggregated over the 24 test dialogues; intervals are obtained by resampling dialogues (or speakers for S1) 1,000 times.

- **L1 (residual leakage).** The proportion of gold items judged as full or partial leaks in the evaluation transcript: L1 = (# full + # partial) / |G|. Full and partial components are reported separately.
- **R1 (detection recall).** The proportion of gold items whose time interval is covered at least 50% by a detected span, either with margins or with the raw word interval.
- **E1 (leak cause).** Each leaked item is assigned one of four causes: `asr_error` if the pipeline ASR did not correctly recognise the item; `time_alignment_error` if the detector span covered the gold interval but the allowed margin was insufficient (coverage < 98%), or if the detector found the same content at a misaligned time; `detection_miss` if the ASR recognised the item and the detector did not find it; and `other` if at least 98% of the gold interval was removed yet the item was still recovered by the evaluation ASR. For the oracle condition S only the last two coverage-based rules apply.
- **O1 (over-redaction).** The fraction of non-target time that is removed: non-target time is the total duration minus the union of gold intervals; O1 = removed∩non-target time / non-target time.
- **U1 (non-target character error rate, CER).** Edit distance between the normalised non-target reference text (gold items removed) and the evaluation transcript after deleting words inside removed intervals and removing any remaining gold surface or digit forms. U1 measures how much non-sensitive content the pipeline distorts.
- **U2 (consultation-type accuracy).** Accuracy of a character n-gram TF-IDF centroid classifier trained on train-split transcripts to predict the five consultation types (claim, loan, change, maturity, coverage) on test dialogues. U2 is auxiliary in this paper and is not interpreted as a substantive outcome beyond its role in the protocol.
- **S1 (speaker EER).** Equal error rate of cosine scoring on ECAPA speaker embeddings [41]. Three attacker modes are implemented: *ignorant* (enrolled on processed speech, tested against original speech), *lazy-informed* (enrolled and tested on processed speech) and *semi-informed* (a linear discriminant projection fitted on train-split anonymised embeddings, a scaled-down variant of the VoicePrivacy semi-informed attacker). VPC 2026 ranks systems by a semi-informed attacker built from fused ECAPA and WavLM features fine-tuned on anonymised data [8]; our semi-informed attacker is not directly comparable to it, and the ignorant/lazy-informed definitions follow the VoicePrivacy attacker-challenge vocabulary [42]. In the Zeroth S2 configuration, PLDA and adapted modes are present in the schema but the reported record contains the ignorant and semi-informed modes only.

**Table 2.** Paired conditions applied to the same utterances.

| Condition | Voice conversion | Redaction | Order / definition |
|---|---|---|---|
| A | – | – | Original baseline |
| B | ✓ | – | Voice conversion only |
| C | – | ✓ | ASR → detection → redaction (asr→detect→redact) |
| D1 | ✓ (after redaction) | ✓ | Original → ASR → detect → redact → VC (proposed order) |
| D2 | ✓ (before redaction) | ✓ | VC → ASR on converted audio → detect → redact (order-effect condition) |
| S | – | oracle spans | Gold intervals removed directly (limit with perfect detection) |
| D1_LN | ✓ | ✓ + length normalisation | D1 with number/amount intervals normalised to ≥ 1.5 s |
| S_LN | – | oracle + length normalisation | S with length normalisation |

*Note.* D2_LN is defined in the protocol schema (`configs/final.yaml`) but was not run in the main experiments; it is excluded from the reported results.

---

## 4. Reproducible Testbed

### 4.1 Synthetic Korean insurance dialogues

The main experiment uses 54 completely fictional dialogues generated deterministically by `voicedeid/scripts_gen.py` with seed 20261218: 30 training dialogues and 24 test dialogues. Scripts are built from train-only (v1) and test-only (v2) template cores across five consultation types — claim (보험금_청구), loan inquiry (대출_문의), contract change (계약_변경), maturity (만기_안내) and coverage review (보장_점검) — so that train and test templates do not overlap. All names, numbers, addresses, amounts and clinical terms are fabricated; no real customer or counsellor data is used. The test split contributes 314 gold items: 118 personal information, 102 credit information, 70 medical history and 24 unique identifiers (re-derived from the deterministic generator at the same seed). The 24 test dialogues have 336 turns.

Each dialogue is voiced with edge-tts [43]. The configured Korean voices are `ko-KR-SunHiNeural` (female), `ko-KR-InJoonNeural` (male) and `ko-KR-HyunsuMultilingualNeural`; during preparation the Hyunsu voice closed connections before audio arrived, so `tts.py` falls back to InJoon and records actual voices and fallback events in the manifest. The main runs therefore use two voices in practice. This is a limitation for speaker verification on the synthetic axis (Section 8), and the reason speaker re-identification is measured separately on real read speech from Zeroth-Korean.

**Figure 1.** Overview of the paired-condition pipeline: pipeline ASR → span detection (rule or rule + LLM) → time-aligned redaction → optional voice conversion, with an independent evaluation ASR and gold-item matching. *[Figure file placeholder: `paper/csl/figures/fig1_pipeline.(pdf|png)` — not yet generated; see `figures/README.md` for specification.]*

### 4.2 Zeroth-Korean speaker axis

Zeroth-Korean (OpenSLR 40, CC BY 4.0) is a Korean read-speech corpus [44]. The adapter selects speakers with at least four usable utterances: 114 of the original 115 speakers qualify. It assigns 57 speakers to train and 57 to test with an empty intersection, enrols each speaker with two utterances, and uses two utterances per speaker for testing (114 test utterances). Audio is kept locally and never committed or redistributed. The Zeroth S2 configuration applies conditions A and B (and no gold-based content metrics) and is run for each α value. The mean F0, ECAPA cosine similarity between A and B, and U1 for the test split are computed as secondary evidence about how conversion changed the signal.

### 4.3 ASR, detection, redaction and voice conversion

The pipeline ASR is faster-whisper `small` (CPU, int8, beam 5, VAD on, language ko, revision hf-main) and the evaluation ASR is faster-whisper `large-v3-turbo` (CPU, int8, beam 5, VAD off, language ko). The evaluation model is never used in processing [45, 46].

The rule/lexicon detector (`DeidTargetDetector`) combines: digit-run extraction over ASCII digits and Korean verbal numerals, with separators and connecting particles skipped; length- and prefix-based classification (16 → card, 13 → rrn, `01` + 10–11 → phone, otherwise account); road-name address patterns; amount parsing with context triggers; name patterns around "성함/이름"; and strong dictionary terms for medical history, credit context and personal context. A weak term such as "이자" is used only when a trigger is nearby. Each detected character span is mapped to the minimum start and maximum end of overlapping ASR words and widened by margins: 0.12 s base, or 0.20 s when the minimum word probability is below 0.60. Confidence is the rule confidence multiplied by min(1, min word probability / 0.8 + 0.2).

The LLM detector is a local Ollama [47] model `gemma4:26b` (25.2 B parameters, Q4_K_M quantisation, digest `001e5dafc3c77684c2307ebc6ab8e336e10c9b18eca52acf547d72fc83c3ca8c`, metadata from `/api/show`). The prompt (Appendix C) asks the model to return a JSON object with exact substrings and one of four categories; the request uses a JSON schema, `num_ctx` 8192, `num_predict` 2048, `think` false and a 300 s timeout. Returned candidates are located in the ASR transcript by exact substring search and, failing that, by whitespace-stripped search; candidates are assigned confidence 0.7 and are not marked as numeric items. The detector merges rule and LLM candidates by keeping the longest span first and dropping overlaps, so the LLM acts as an additional detector rather than a replacement; an LLM connection or response error is recorded and cannot block rule detection.

Redaction sets the selected waveform intervals to silence with a 5 ms fade, merges intervals separated by less than 0.02 s and, for the LN variants, extends number/amount intervals to a centred duration of at least 1.5 s. Voice conversion is the self-implemented McAdams LPC warping: per frame, linear-prediction coefficients a<sub>k</sub> are replaced by a<sub>k</sub>·α<sup>k</sup>, the residual is resynthesised and overlap-added; order 16, frame length 512 samples, hop 128 samples at 16 kHz. For each utterance, α is jittered by a uniform draw in ±0.08 and clipped to [0.55, 0.97]. Speaker embeddings use SpeechBrain `spkrec-ecapa-voxceleb` on CPU [41, 48].

### 4.4 Protocol, provenance and verification

Every run writes a `manifest.json` with a `protocol_hash` (SHA-256 of the canonical JSON configuration), a `code_hash` (SHA-256 over the source files of the `voicedeid` package), the git commit and branch, model provenance (including the Ollama digest), the environment (Python, library versions, pip freeze, CPU, ffmpeg) and artifact SHA-256 values. The protocol was frozen as annotated tag `main-protocol-v1` on commit `8cb37a9f99d425b977bfa5b61e352c64c6501b5b`. All five main runs (three Zeroth α runs and two main runs) recorded that commit, a clean tracked tree (`dirty=false`, `untracked_files=0`), zero raw errors and successful verification. `python -m voicedeid.verify` re-checks structure, protocol hash, artifact hashes and schema without modifying the run; `scripts/recompute_metrics.py`, implemented independently with only the standard library, numpy and scipy, recomputes `metrics.csv` and `comparisons.csv` from `raw.jsonl` and the stored embeddings and matched the originals for all five runs. Table 3 summarises the data and environment; Appendix B lists per-run sizes and timings.

**Table 3.** Data, models and environment of the main runs.

| Component | Setting |
|---|---|
| Synthetic data | 54 fully fictional dialogues (30 train / 24 test), 5 consultation types, generator seed 20261218; test gold items 314 |
| Synthetic speech | edge-tts; voices in actual use: `ko-KR-SunHiNeural`, `ko-KR-InJoonNeural` (Hyunsu → InJoon fallback recorded) |
| Real speech (speaker axis) | Zeroth-Korean (OpenSLR 40, CC BY 4.0): 114 speakers (57 train / 57 test), 2 enrolment + 2 test utterances per speaker, 114 test utterances |
| Pipeline ASR | faster-whisper `small`, CPU int8, beam 5, VAD on, language ko |
| Evaluation ASR | faster-whisper `large-v3-turbo`, CPU int8, beam 5, VAD off, language ko |
| Rule detector | `rule_lexicon_v1` (digits/verbal numerals, amounts with triggers, addresses, names, lexicon) |
| LLM detector | Ollama `gemma4:26b`, 25.2 B, Q4_K_M, digest `001e5daf…c3ca8c`, timeout 300 s |
| Redaction | silence, fade 5 ms, merge gap 0.02 s, margin 0.12 s (+0.08 s low confidence), LN duration 1.5 s |
| Voice conversion | McAdams LPC warping, order 16, frame 512, hop 128, α 0.90, jitter 0.08, α ∈ [0.55, 0.97], per turn |
| Speaker embedding | SpeechBrain `spkrec-ecapa-voxceleb` (ECAPA-TDNN), CPU |
| Machine | Windows 11, Intel 12 logical CPUs, 31.8 GiB RAM, RTX 3050 present but PyTorch 2.16.0+cpu (CPU-only execution), Python 3.13.3 |
| Protocol | tag `main-protocol-v1` → `8cb37a9`; seed 20261218; five runs, clean tree, `verify ok`, `recompute` matched |

---

## 5. Experimental Setup

All uncertainty intervals are percentile bootstrap intervals, with 1,000 resamples for content metrics and their comparisons and 400 speaker-level resamples for EER intervals and EER comparisons. For content metrics in the main experiment, resampling is at the dialogue level and items are paired by dialogue; for S1, resampling is at the speaker level. The difference between the rule and LLM runs is computed by pairing the same 24 test dialogues and resampling dialogues 1,000 times (LLM − rule). The difference between D1 and D2 is computed with a paired dialogue-level bootstrap clustered by speaker, as are the D1 − B and D1 − C primary comparisons. The two pre-specified primary comparisons (L1: D1 vs B; S1: D1 vs C) receive Holm adjustment; D1 vs D2 and the LLM comparisons are labelled exploratory.

Two further analyses are post hoc and are marked as such wherever reported: the target-unit 2×2 comparison (Section 6.2) and the E1 decomposition for the main runs (Section 6.3). The speaker-axis results in Section 6.4 use only the three pre-specified α values (0.90, 0.80 and 0.70); a wider α range (for example 0.60 and 0.97), learned voice conversion such as Seed-VC, and validation on real call-centre data are left to future work and revision. All synthetic-data numbers in this paper are taken from the run record of `docs/본실행_기록.md` and the archived run outputs.

---

## 6. Results

### 6.1 Baselines, redaction alone and the oracle limit

Table 4 reports the test-split metrics for the four redaction conditions (C, D1, D2, D1_LN) under the rule detector and the LLM-augmented detector. The identity (A) and conversion-only (B) conditions carry no redaction, so their content metrics serve only as references; they are included in the archived `metrics.csv`. The oracle condition S removes the gold intervals directly and yields L1 = 1/314 under both detectors: the single residual leak is the same item, `test_loan_v2_p0_022 / g09 / credit_info·premium`, where the evaluation ASR recovered "1000" (partial, 3/5 digits) after the gold interval had been more than 98% removed; its cause is `other`. Even with perfect detection, therefore, a small residual path through evaluation-side recognition remains, which is why the results are framed as risk reduction.

Redaction alone (C, rule) leaves 20.4% of gold items leaked at least partially, and adding voice conversion after redaction (D1) gives a very similar number (19.8%); the main effect on L1 comes from the detector. With the LLM-augmented detector, L1 falls to 7.0–10.2% across C, D1, D2 and D1_LN, while R1 rises from 75.5–77.7% to 89.8–93.0%.

**Table 4.** Main test results: rule-based detector vs rule + LLM detector. Values are test-split aggregates; Δ is LLM − rule with a paired dialogue-level bootstrap 95% CI (24 dialogues, 1,000 resamples).

**Figure 2.** Condition-wise L1 (residual leakage) and R1 (detection recall) for C, D1, D2 and D1_LN under the rule detector and the rule + LLM detector. *[Figure file placeholder: `paper/csl/figures/fig2_l1_r1.(pdf|png)` — not yet generated; values from Table 4.]*

| Condition | Metric | Rule | LLM | Δ (95% CI) |
|---|---|---:|---:|---|
| C | L1 | 0.2038 | 0.0701 | −0.1304 [−0.1653, −0.0951] |
| C | R1 | 0.7771 | 0.9299 | +0.1474 [+0.1048, +0.1919] |
| C | O1 | 0.0595 | 0.0797 | +0.0201 [+0.0155, +0.0248] |
| C | U1 | 0.1882 | 0.2126 | +0.0233 [+0.0005, +0.0460] |
| D1 | L1 | 0.1975 | 0.0796 | −0.1150 [−0.1481, −0.0817] |
| D1 | R1 | 0.7771 | 0.9204 | +0.1402 [+0.0970, +0.1835] |
| D1 | O1 | 0.0595 | 0.0803 | +0.0207 [+0.0150, +0.0265] |
| D1 | U1 | 0.1972 | 0.2267 | +0.0294 [+0.0114, +0.0472] |
| D2 | L1 | 0.2102 | 0.1019 | −0.1070 [−0.1498, −0.0711] |
| D2 | R1 | 0.7548 | 0.8981 | +0.1427 [+0.1015, +0.1824] |
| D2 | O1 | 0.0612 | 0.0754 | +0.0142 [+0.0091, +0.0195] |
| D2 | U1 | 0.1887 | 0.2108 | +0.0215 [−0.0012, +0.0444] |
| D1_LN | L1 | 0.1911 | 0.0732 | −0.1115 [−0.1437, −0.0778] |
| D1_LN | R1 | 0.7771 | 0.9268 | +0.1436 [+0.1017, +0.1880] |
| D1_LN | O1 | 0.0696 | 0.0877 | +0.0181 [+0.0122, +0.0241] |
| D1_LN | U1 | 0.2224 | 0.2356 | +0.0128 [−0.0139, +0.0356] |

*Note.* Δ CI bounds that include zero: D2·U1 [−0.0012, +0.0444] and D1_LN·U1 [−0.0139, +0.0356]. The C·U1 interval [+0.0005, +0.0460] lies just above zero. A and B are reference conditions without redaction; their metrics are included in the archived `metrics.csv`.

### 6.2 Rule detector versus LLM-augmented detector

Table 4 shows a consistent pattern across all four redaction conditions: the LLM-augmented detector lowers L1 by 0.107–0.130 and raises R1 by 0.140–0.147. The price is visible in the over-redaction and utility columns. O1 rises by 1.4–2.1 percentage points with confidence intervals that exclude zero in every condition. U1 rises by 1.3–2.9 points; the interval excludes zero for C and D1 and includes zero for D2 and D1_LN. Voice conversion after redaction does not change the detection metrics (R1 is identical for C and D1 under both detectors), which is expected because VC is applied after detection in these conditions.

At the target-unit level, pairing the same target (`dialogue_id`, `condition`, `item_id`) across the two detectors on the test split gives 1,256 observations from C, D1, D2 and D1_LN (314 items × 4 conditions). Table 5 shows the 2×2 comparison. The LLM recovers 153 target units that the rule detector leaves leaked, and it leaves 3 units leaked that the rule detector removed: the net direction is strongly favourable. By category, the largest gains are in credit information (65 units) and medical history (58 units); personal information and unique identifiers contribute 15 each.

**Table 5.** Target-unit 2×2 comparison on the test split (C, D1, D2, D1_LN; 1,256 paired observations).

| Category | Leaked under rule → removed under LLM | Leaked only under LLM (removed under rule) |
|---|---:|---:|
| Personal information | 15 | 0 |
| Unique identifier | 15 | 1 |
| Credit information | 65 | 1 |
| Medical history | 58 | 1 |
| **Total** | **153** | **3** |

Representative synthetic examples illustrate the gain and the cost. In `test_change_v2_p0_004 / C / credit_info·premium`, the rule detector left "월 보험료는 7만 5천 원이 그대로 나가고 있어요." and the LLM transcript was "월 보험료는 그대로 나가고 있어요."; in `test_change_v2_p0_014 / D1 / medical·surgery`, "두 달 전에 항암치료 받아서 일하는 날이 줄었어요." became "두 달 전에 받아서 일하는 날이 줄었어요."; in the same dialogue and condition, the rule local hypothesis was a partial resident-registration number ("00010") while the LLM transcript was empty. Conversely, the three LLM-only leaks were the resident-registration fragment "000101" in `test_change_v2_p0_014 / D2`, "월 보험료는 8만 5천원이에요." in `test_claim_v2_p1_021 / D2 / premium`, and "진단을 받고 CT 받았어요." in `test_coverage_v2_p0_008 / D1 / test`. All examples come from synthetic scripts and synthetic speech. This unit-level analysis and the examples are post hoc exploratory analyses of the saved raw records; no multiplicity correction or confirmatory claim is attached to them.

**Figure 4.** Illustrative residual-leakage examples from the synthetic test split (corresponding to Table C1). *[Figure file placeholder: `paper/csl/figures/fig4_example.(pdf|png)` — not yet generated.]*

### 6.3 Order effect (D1 vs D2), length normalisation and leak causes

Point estimates suggest that converting before redacting (D2) is slightly worse for residual leakage than redacting before converting (D1): with the rule detector L1 is 0.1975 (D1) vs 0.2102 (D2), and with the LLM detector 0.0796 vs 0.1019. Detection recall also point-estimates lower in D2 (R1 0.7771 vs 0.7548 under rule; 0.9204 vs 0.8981 under LLM), consistent with voice conversion perturbing ASR and detection boundaries. Over-redaction and U1 are slightly lower in D2 than in D1 (e.g. U1 0.1887 vs 0.1972 under rule). Table 8 reports the paired dialogue-level bootstrap comparisons (clustered by speaker, 1,000 resamples for L1 and 400 speaker resamples for S1) extracted from the saved `comparisons.csv` of both runs.

For residual leakage, the order difference D1 − D2 is small and its 95% confidence interval includes zero under both detectors: −0.0127 [−0.0542, 0.0268] under the rule detector (p_raw = 0.5754) and −0.0223 [−0.0543, 0.0064] under the LLM detector (p_raw = 0.1618). These D1 − D2 rows are exploratory and receive no Holm adjustment. Taken together, the point estimates are consistently in the direction of slightly lower leakage for D1, but the data do not show a statistically distinguishable ordering effect on L1 in this sample.

Table 8 also gives the two pre-specified primary comparisons, to which Holm adjustment is applied (Section 5). Adding redaction to voice conversion (L1: D1 vs B) lowers residual leakage from 0.9140 (B) to 0.1975 (D1) under the rule detector (diff = −0.7166, 95% CI [−0.7708, −0.6611], p_raw = 0.0020, p_holm = 0.0040) and from 0.9108 to 0.0796 under the LLM detector (diff = −0.8312, 95% CI [−0.8714, −0.7829], p_raw = 0.0020, p_holm = 0.0040). For S1 (semi-informed EER), the D1 vs C comparison is 0.2440 (D1) vs 0.2373 (C) under the rule detector (diff = +0.0067, 95% CI [−0.0125, 0.0232], p_raw = p_holm = 0.6683) and 0.2280 vs 0.2046 under the LLM detector (diff = +0.0234, 95% CI [0.0014, 0.0490], p_raw = p_holm = 0.0449). The exploratory S1 rows for D1 vs D2 are −0.0300 [−0.0541, −0.0109] (p_raw = 0.0150) under rule and −0.0030 [−0.0225, 0.0125] (p_raw = 0.5786) under LLM. Because the synthetic axis is voiced by only two edge-tts speakers, these S1 rows are reported for completeness as auxiliary numbers and are not interpreted as speaker-verification evidence (Section 8, limitation 3); speaker-EER claims rest on the Zeroth-Korean results in Section 6.4.

**Table 8.** Pre-specified primary comparisons and exploratory order-effect comparisons from the saved `comparisons.csv` of the two main runs (paired bootstrap, 1,000 resamples for L1 and 400 speaker resamples for S1).

| Comparison | Metric | Run | Estimate (a) | Estimate (b) | Diff (a − b) | 95% CI | p_raw | p_holm |
|---|---|---|---:|---:|---:|---|---:|---:|
| D1 vs B | L1 | Rule | 0.1975 | 0.9140 | −0.7166 | [−0.7708, −0.6611] | 0.0020 | 0.0040 |
| D1 vs B | L1 | LLM | 0.0796 | 0.9108 | −0.8312 | [−0.8714, −0.7829] | 0.0020 | 0.0040 |
| D1 vs C | S1 (EER, semi-informed)† | Rule | 0.2440 | 0.2373 | +0.0067 | [−0.0125, 0.0232] | 0.6683 | 0.6683 |
| D1 vs C | S1 (EER, semi-informed)† | LLM | 0.2280 | 0.2046 | +0.0234 | [0.0014, 0.0490] | 0.0449 | 0.0449 |
| D1 vs D2 | L1 | Rule | 0.1975 | 0.2102 | −0.0127 | [−0.0542, 0.0268] | 0.5754 | — |
| D1 vs D2 | L1 | LLM | 0.0796 | 0.1019 | −0.0223 | [−0.0543, 0.0064] | 0.1618 | — |
| D1 vs D2 | S1 (EER, semi-informed)† | Rule | 0.2440 | 0.2740 | −0.0300 | [−0.0541, −0.0109] | 0.0150 | — |
| D1 vs D2 | S1 (EER, semi-informed)† | LLM | 0.2280 | 0.2310 | −0.0030 | [−0.0225, 0.0125] | 0.5786 | — |

*Note.* a and b are the first- and second-named conditions (a = D1 in every row); diff = a − b; Estimate is the condition mean (L1: item-leak indicator; S1: semi-informed EER). For L1 the paired item values are resampled by speaker cluster; for S1 speakers are resampled. `p_holm` is the Holm-adjusted p value for the two pre-specified primary comparisons (L1: D1 vs B; S1: D1 vs C) and is blank in `comparisons.csv` for the exploratory D1 vs D2 rows (shown as "—"). †S1 on the synthetic axis is computed on dialogues synthesised with two edge-tts voices only and is auxiliary; speaker-EER conclusions rely on Zeroth-Korean (Section 6.4).

Length normalisation of number and amount intervals (D1_LN) changes the point estimates only modestly relative to D1: under rule L1 is 0.1911 vs 0.1975 and O1 0.0696 vs 0.0595; under LLM L1 is 0.0732 vs 0.0796, O1 0.0877 vs 0.0803 and U1 0.2356 vs 0.2267. The effect is small in this test set and is reported as a point comparison; no confirmatory test is attached.

The E1 leak-cause decomposition is generated by `scripts/make_analysis_report.py --run-dir runs/<run_id>` from `raw.jsonl` and written to `analysis.md` (test split; conditions × four categories × four causes with counts and rates); Table 7 reports both main runs. Under the rule detector, 60–66 of the 314 gold items leak in each redaction condition (C 64, D1 62, D2 66, D1_LN 60), and most leaks are `asr_error` (49–54 items, 76.6–81.8% of a condition's leaks); `detection_miss` accounts for 8–11 items (12.1–17.2%), `time_alignment_error` for 2–3 and `other` for 0–2. By category, personal information is the exception to the ASR-dominated pattern: 7–8 of its 15–19 leaks are detection misses (0.3684–0.4706), whereas credit-information leaks are mostly ASR errors (19–20 of 22–24) and the four or five unique-identifier leaks per condition are all ASR errors except one time-alignment error in D1. With the LLM-augmented detector, the number of leaks falls to 22–32 per condition and the remaining mix shifts: `asr_error` still accounts for 65.2–72.0% of leaks (15–23 items), `detection_miss` (6–7 items, 18.8–31.8%) is concentrated in personal information (6–7 of 12–14 personal-information leaks in every condition, 0.4286–0.5833), and `time_alignment_error` remains small (0–3 items). Unique-identifier leaks disappear in C and D1 (0 items) and three remain in D2 (two `asr_error`, one `time_alignment_error`). Credit-information and medical leaks under the LLM detector are almost entirely ASR errors (all but two of 27 credit-information leaks, and all 20 medical leaks, across the four conditions). The analysis script also prints the D1/D2 point-difference table (L1, R1, O1, U1, S1); the D1 − D2 point differences from the two `analysis.md` reports (L1 −0.0127 rule / −0.0223 LLM; R1 +0.0223 / +0.0223; O1 −0.0017 / +0.0049; U1 +0.0085 / +0.0159; S1 semi-informed −0.0300 / −0.0030) are consistent with Tables 4 and 8.

**Table 7.** E1 leak-cause decomposition for the main runs `main_cpu_rule_v1` (rule) and `main_cpu_llm_v1` (rule + LLM), test split: total leaked items and counts with within-row rates by cause, for each condition × category combination.

| Run | Condition | Category | Total leaks | asr_error | detection_miss | time_alignment_error | other |
|---|---|---|---:|---:|---:|---:|---:|
| Rule | C | personal_info | 17 | 9 (0.5294) | 8 (0.4706) | 0 (0.0000) | 0 (0.0000) |
| Rule | C | unique_id | 4 | 4 (1.0000) | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |
| Rule | C | credit_info | 24 | 20 (0.8333) | 0 (0.0000) | 2 (0.0833) | 2 (0.0833) |
| Rule | C | medical | 19 | 16 (0.8421) | 3 (0.1579) | 0 (0.0000) | 0 (0.0000) |
| Rule | D1 | personal_info | 16 | 9 (0.5625) | 7 (0.4375) | 0 (0.0000) | 0 (0.0000) |
| Rule | D1 | unique_id | 5 | 4 (0.8000) | 0 (0.0000) | 1 (0.2000) | 0 (0.0000) |
| Rule | D1 | credit_info | 23 | 20 (0.8696) | 0 (0.0000) | 2 (0.0870) | 1 (0.0435) |
| Rule | D1 | medical | 18 | 16 (0.8889) | 2 (0.1111) | 0 (0.0000) | 0 (0.0000) |
| Rule | D2 | personal_info | 19 | 11 (0.5789) | 7 (0.3684) | 1 (0.0526) | 0 (0.0000) |
| Rule | D2 | unique_id | 4 | 4 (1.0000) | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |
| Rule | D2 | credit_info | 22 | 19 (0.8636) | 0 (0.0000) | 2 (0.0909) | 1 (0.0455) |
| Rule | D2 | medical | 21 | 20 (0.9524) | 1 (0.0476) | 0 (0.0000) | 0 (0.0000) |
| Rule | D1_LN | personal_info | 15 | 8 (0.5333) | 7 (0.4667) | 0 (0.0000) | 0 (0.0000) |
| Rule | D1_LN | unique_id | 4 | 4 (1.0000) | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |
| Rule | D1_LN | credit_info | 22 | 20 (0.9091) | 0 (0.0000) | 2 (0.0909) | 0 (0.0000) |
| Rule | D1_LN | medical | 19 | 17 (0.8947) | 2 (0.1053) | 0 (0.0000) | 0 (0.0000) |
| LLM | C | personal_info | 13 | 6 (0.4615) | 7 (0.5385) | 0 (0.0000) | 0 (0.0000) |
| LLM | C | unique_id | 0 | — | — | — | — |
| LLM | C | credit_info | 6 | 6 (1.0000) | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |
| LLM | C | medical | 3 | 3 (1.0000) | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |
| LLM | D1 | personal_info | 13 | 6 (0.4615) | 7 (0.5385) | 0 (0.0000) | 0 (0.0000) |
| LLM | D1 | unique_id | 0 | — | — | — | — |
| LLM | D1 | credit_info | 6 | 6 (1.0000) | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |
| LLM | D1 | medical | 6 | 6 (1.0000) | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |
| LLM | D2 | personal_info | 14 | 7 (0.5000) | 6 (0.4286) | 1 (0.0714) | 0 (0.0000) |
| LLM | D2 | unique_id | 3 | 2 (0.6667) | 0 (0.0000) | 1 (0.3333) | 0 (0.0000) |
| LLM | D2 | credit_info | 9 | 8 (0.8889) | 0 (0.0000) | 1 (0.1111) | 0 (0.0000) |
| LLM | D2 | medical | 6 | 6 (1.0000) | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |
| LLM | D1_LN | personal_info | 12 | 5 (0.4167) | 7 (0.5833) | 0 (0.0000) | 0 (0.0000) |
| LLM | D1_LN | unique_id | 0 | — | — | — | — |
| LLM | D1_LN | credit_info | 6 | 5 (0.8333) | 0 (0.0000) | 1 (0.1667) | 0 (0.0000) |
| LLM | D1_LN | medical | 5 | 5 (1.0000) | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |

*Note.* Counts and within-row rates are taken from the archived `analysis.md` reports of the two runs (test split). Combinations with no leaked item (LLM: unique_id under C, D1 and D1_LN) are shown as 0 with “—” for the cause rates. E1 is a descriptive decomposition within the observed sample; it does not support causal claims about why an individual item leaked, and it is not an estimate for real speech.

### 6.4 Speaker re-identification on Zeroth-Korean (RQ4)

Table 6 reports test-split speaker verification results on 114 real speakers (57/57 split, 114 test utterances) for the three pre-specified α values. At α = 0.90, condition B yields EER of 3.5% (ignorant) and 5.3% (semi-informed), compared with 0.0% and 2.0% for original audio A. Lowering α to 0.80 gives 5.7%/7.0% and to 0.70 gives 7.9%/8.7%. The A–B ECAPA cosine similarity falls from 0.7666 to 0.6007, and the mean F0 of converted audio moves from 205.01 Hz to 199.31 Hz (−5.70 Hz) at α = 0.90, and to 199.67 Hz (−5.34 Hz) and 199.78 Hz (−5.23 Hz) at 0.80 and 0.70. The utility cost appears in U1 for condition B: 0.0770 at α = 0.90, 0.0929 at 0.80 and 0.1142 at 0.70, whereas A's U1 is 0.0630 for all rows because it is the same original audio. In short, more aggressive warping (lower α) moves EER only into the high single digits while degrading non-target text fidelity.

These EER values should not be read as a strong anonymisation result. The McAdams transformation is a single lightweight DSP baseline, the attacker implementations are our scaled-down versions, and the corpus is read speech from 114 speakers. The practical interpretation is that this class of conversion yields, at most, a modest reduction of re-identification risk on the speaker axis.

**Table 6.** Zeroth S2 speaker verification on the test split (114 speakers, 114 test utterances): EER with speaker-level bootstrap 95% CI (400 resamples).

| α | A ignorant EER | A semi-informed EER | B ignorant EER [95% CI] | B semi-informed EER [95% CI] | A–B ECAPA cosine | F0 A→B Hz (Δ) | U1 A / B |
|---:|---|---|---|---|---:|---|---:|
| 0.90 | 0.0000 | 0.0203 | 0.0351 [0.0200, 0.0500] | 0.0526 [0.0303, 0.0857] | 0.7666 | 205.01→199.31 (−5.70) | 0.0630 / 0.0770 |
| 0.80 | 0.0000 | 0.0203 | 0.0570 [0.0395, 0.0759] | 0.0702 [0.0333, 0.0975] | 0.6613 | 205.01→199.67 (−5.34) | 0.0630 / 0.0929 |
| 0.70 | 0.0000 | 0.0203 | 0.0789 [0.0585, 0.1000] | 0.0867 [0.0512, 0.1143] | 0.6007 | 205.01→199.78 (−5.23) | 0.0630 / 0.1142 |

*Note.* A ignorant EER 95% CI is [0.0000, 0.0000]; A semi-informed EER CI is [0.0057, 0.0312] in all three rows. F0 is a post-hoc estimate obtained by deterministically reconstructing B audio from the original Zeroth WAVs and the recorded McAdams α/jitter/seed, using 40 ms Hamming frames, 20 ms hop, 70–400 Hz autocorrelation, RMS 0.01 and peak correlation 0.30; it is not a byte-level comparison of stored converted waveforms, because B WAVs were not retained.

**Figure 3.** α sensitivity of speaker EER (ignorant, semi-informed) and U1 on Zeroth-Korean at the three evaluated points (α = 0.90, 0.80, 0.70; Table 6). *[Figure file placeholder: `paper/csl/figures/fig3_alpha.(pdf|png)` — not yet generated.]*

Only the three pre-specified α values are evaluated in this submission. A wider α range (for example 0.60 and 0.97), learned voice conversion such as Seed-VC, and validation on real call-centre data are future work and revision items rather than results reported here.

### 6.5 LLM call cost and failure behaviour

The LLM detector was called for C, D1, D2 and D1_LN on all train and test dialogues: 216 calls in total (from `llm_calls.jsonl`). There were zero failures, zero empty response bodies and zero empty item lists. The mean latency was 10.317 s, the median 10.217 s and the maximum 42.551 s. The model added 572 spans (mean 10.43 characters, median 8 characters) on top of rule detections, and 23 candidate strings could not be located in the transcript (in 21 calls), which are recorded as unmatched. Locally hosted inference thus avoided external network calls, but at roughly ten seconds per dialogue-condition unit it is a real latency cost for live deployment; the main CPU runs took 5 h 59 min 52 s (rule) and 6 h 14 min 15 s (LLM).

---

## 7. Discussion

**Main finding.** Across the four redaction conditions, an LLM-augmented detector reduces residual content leakage from about one in five items to about one in ten or fewer, and it buys this reduction mainly through recall: rule detection misses about a quarter of gold items, while the union with the LLM raises recall into the nineties. The cost is a modest increase in over-redaction and in non-target transcription error. In an insurance setting, where the goal is to prevent recovery of identifiers, amounts and diagnoses from stored recordings, the asymmetry is favourable: 153 units recovered against 3 lost. That said, the residual leakage is still 7–10%, and even oracle redaction leaves one item in 314 partially recoverable. Any operational deployment would therefore need a residual-risk monitoring step rather than a one-off claim of de-identification.

**Order effect and length normalisation.** D2 estimates slightly higher leakage than D1 and slightly lower detection recall. The mechanism is plausible: voice conversion changes spectral detail before ASR, so the second-stage transcription and detection see perturbed input; conversely D2 spends redaction on a converted signal and obtains slightly lower U1. The paired intervals in Table 8 show that the D1 − D2 difference in L1 is small and includes zero in both runs (p_raw = 0.5754 with the rule detector; 0.1618 with the LLM detector), so a statistically distinguishable ordering effect is not established in this sample. The absence of a detectable ordering penalty for the proposed order (redact then convert) is the practically useful conclusion: the pipeline that removes sensitive audio first and converts what remains is at least as good on leakage in the point estimates, and it does not propagate conversion errors into the redaction stage. Length normalisation of numeric intervals gives small point changes and slightly raises over-redaction; it is a low-cost option that can hide duration cues but is not a substitute for better detection.

**Speaker axis.** The McAdams LPC-warping baseline moves speaker EER only into the 3–9% range as α is lowered from 0.90 to 0.70 while U1 rises. The honest reading is that lightweight conversion alone does not deliver robust anonymity: a semi-informed attacker with a learned projection still reaches low EER, and our attacker is weaker than the VoicePrivacy 2026 fused attacker [8]. This matters for the Korean insurance context because a pragmatic pipeline that combines audio redaction with a lightweight conversion should not be assumed to protect the counsellor's or the customer's voice identity; neural anonymisers would be needed for that, and Korean is not among the languages evaluated by the VoicePrivacy 2026 plan [8]. Our result gives a quantitative "how much" for this light baseline rather than a competing system.

**Legal and practical reading.** In statutory terms, the content side speaks to PIPA Art. 2, the Enforcement Decree Art. 19, the Credit Information Act and PIPA Art. 23; the speaker side speaks to the Commission's statement that voice itself is personal information and to the pseudonymisation guidelines' counsellor-voice examples [1, 3, 4]. The metrics map as follows: R1 approximates how well the processing identifies protected items at all; L1 and E1 show what remains recoverable and through which route (ASR error, detector miss, time alignment); O1 and U1 quantify the utility damage; S1 quantifies re-identification risk after voice conversion. This mapping does not establish legal compliance, and the special rules for resident registration numbers (PIPA Art. 24-2) and disease/injury information (Credit Information Act Art. 33(2)) remain separate decisions for an insurer. For practitioners, the practical recommendation is to treat the redaction step as the primary protection, use an LLM or similar recall booster where the latency budget allows, retain a conservative margin around detected spans, and monitor residual leakage and speaker EER on held-out data before deploying on real recordings.

**Comparison with prior work.** The direction of our LLM gain is consistent with RedactOR's second-stage audio de-identification adding roughly ten points of recall [12], and the qualitative leak causes we decompose (ASR errors, time alignment, missed detections) echo the causes listed by Trustera [13]. Speech Sanitizer [14] and the recent combined systems [15–19] show that integrated content-and-speaker protection is feasible; our contribution is a transparent, paired, reproducible measurement on Korean insurance calls with an explicit ordering test and an explicit statutory taxonomy. Where those systems report state-of-the-art-like gains from neural components, ours is a small-sample synthetic-first baseline intended to make the measurement itself auditable.

---

## 8. Threats to Validity and Limitations

We list ten limitations. 1 and 2 are external-validity threats; 3–6 are construct and internal-validity threats; 7 concerns the scope of the leak-cause analysis, 8 the design and 9 the operational scope; 10 is a reproducibility-publication limitation.

1. **Synthetic data only.** The main axis uses 100% fictional scripts and TTS. No real AI Hub data were used. AI Hub dataset 71616 (call-centre consultation) was confirmed unavailable on 2026-12-21 and new applications open after February 2027; datasets 98, 571 and 71910 exist only in the inventory (`docs/aihub_inventory.md`) without download or experiments. External validity beyond synthetic Korean insurance scripts is therefore untested, and validation on real call-centre data is left to future work and revision.
2. **Small sample.** The test split has 24 dialogues, 314 gold items and 1,256 target-condition observations (speaker axis: 114 speakers, 114 test utterances). The earlier six-dialogue pilot was exploratory only and is not used for generalisation. Confidence intervals are correspondingly wide, and the study should be read as a small-sample evaluation.
3. **Speaker diversity on the synthetic axis.** Practical synthesis used two edge-tts voices (SunHi, InJoon), so S1 on synthetic dialogues is not meaningful; speaker re-identification is measured only on Zeroth-Korean read speech (114 speakers, read style, not call-centre conversational speech).
4. **One voice-conversion baseline and three α points.** Conversion uses a single self-implemented McAdams LPC warping evaluated at the three pre-specified α values (0.90, 0.80, 0.70); a wider α range (e.g. 0.60 and 0.97) and learned voice conversion such as Seed-VC are left to future work and revision. kNN-VC and FreeVC adapters exist only as stubs (`NotImplementedError`) [49, 50], so no comparison with neural voice-privacy baselines is possible, and the EER improvement is small (3.5%/5.3% at α = 0.90). The semi-informed attacker is an LDA projection on ECAPA embeddings, weaker than the VPC 2026 fused attacker.
5. **No human evaluation.** Restoring what a human listener can recover, naturalness and intelligibility were not measured; all outcomes are automatic metrics. We compensate with confidence intervals, cause decomposition and reproducibility, but listener-based recovery remains a construct-validity gap.
6. **Reconstruction-based post-hoc analysis.** F0 and D1 waveform-level analyses rely on deterministic reconstruction from original audio and recorded McAdams α/jitter/seed, not byte-level comparison with stored converted waveforms, because B/D1 WAV files were not retained.
7. **Descriptive leak-cause decomposition.** E1 (Table 7) assigns one of four causes to each leaked item from the saved `raw.jsonl` records using the coverage-based rules of Section 3.3, and is generated by `voicedeid/analysis.py` and `scripts/make_analysis_report.py` as part of the protocol. It is a post hoc descriptive breakdown within the observed sample and does not establish why an individual item leaked or how leaks would distribute on real speech.
8. **D1 vs D2 and D2_LN.** The paired confidence interval for D1 − D2 is reported from the saved `comparisons.csv` in Section 6.3 (Table 8); its 95% CI includes zero for L1 under both detectors, so the sample does not establish an ordering effect, and the S1 rows on the synthetic axis rest on two edge-tts voices only. D2_LN exists in the schema (`configs/final.yaml`) but was not executed.
9. **No operational conditions.** Streaming/real-time processing, 8 kHz telephony, speaker diarisation and overlapping speech, noise, and multilingual or dialectal variation are absent. LLM latency (mean 10.3 s per call) is recorded as a cost only, and no optimisation of the prompt or model was attempted.
10. **Publication of reproducibility artifacts.** At the time of drafting, the repository had no `LICENSE` file and no public archive of `runs/` (the directory was gitignored); both are addressed by the archive (built and verified: 47 files, SHA-256 `a6fb1cd8b386933869eff7a48e79e3ff973c95e4f576be69abac41660fb77b48`) and the licence files that accompany this manuscript. The archive will be deposited in a public repository with a persistent DOI upon acceptance. The verifier's PASS means structural, hash and schema checks, not independent third-party reproduction or academic approval; there is no preregistration or independent-session evidence beyond the protocol tag.

---

## 9. Conclusions and Outlook

This paper evaluated, under paired conditions, a pipeline that combines audio-level redaction of legally defined sensitive spans with lightweight voice conversion on Korean insurance call recordings. On 54 fictional dialogues and 114 real Zeroth-Korean speakers, an LLM-augmented detector reduced residual content leakage from about 20% to 7–10% and raised detection recall by about 14–15 percentage points, at a small cost in over-redaction and non-target text accuracy, rescuing 153 target units against 3 harmed. Redacting before converting did not increase estimated leakage relative to converting first: the paired D1 − D2 difference in L1 was small and its 95% CI included zero under both detectors (Table 8), and the leak-cause decomposition (Table 7) shows that residual leaks are dominated by ASR errors (76.6–81.8% of leaks under the rule detector and 65.2–72.0% under the LLM detector), with detection misses concentrated in personal information. McAdams conversion at α = 0.90 raised speaker EER only to 3.5% (ignorant) and 5.3% (semi-informed), and lower α improved that figure only into the high single digits while costing utility. Even oracle redaction left 1/314 items partially recoverable. The appropriate conclusion is a measurable reduction of residual leakage and re-identification risk, not anonymisation.

Future work follows directly from the limitations: evaluate on real Korean call-centre data once AI Hub access permits; widen the α range beyond the three evaluated points (e.g. 0.60 and 0.97); replace the single DSP baseline with learned voice-conversion baselines such as Seed-VC (kNN-VC, FreeVC) and a stronger semi-informed attacker; extend to streaming and 8 kHz telephony with diarisation and overlapping speech; add listener-based human evaluation; enlarge the sample; and deposit the evaluation-record archive with a persistent identifier so that the reported tables can be independently recomputed.

---

## CRediT authorship contribution statement

**Jongjae Lee:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Writing – review & editing, Visualization, Project administration.

## Declaration of competing interest

The author declares that he has no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Funding

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

## Data availability

The code, configuration files and the deterministic synthetic-data generator are available at https://github.com/leeyonsei78/open_voice_deid (branch `paper/csl-submission`; protocol tag `main-protocol-v1`, commit `8cb37a9f99d425b977bfa5b61e352c64c6501b5b`). Synthetic dialogues are regenerated exactly from seed `20261218`. Zeroth-Korean (OpenSLR 40, https://openslr.org/40) is released under CC BY 4.0 and is not redistributed here; the audio is obtained from the original source. Evaluation records (manifests, metrics, comparisons, raw items, embeddings and analysis reports, excluding audio) are archived as `open_voice_deid_eval_v1.zip` (47 files across the five runs; SHA-256 `a6fb1cd8b386933869eff7a48e79e3ff973c95e4f576be69abac41660fb77b48`). After extraction, `voicedeid.verify` on `main_cpu_rule_v1` returned `ok: true` (432 records; no errors or warnings), and the independent recomputation matched `metrics.csv` and `comparisons.csv`. The archive is available from the corresponding author on reasonable request and will be deposited in a public repository with a persistent DOI upon acceptance. No new audio recordings were collected and no human participants were recruited.

## Declaration of generative AI and AI-assisted technologies in the writing process

During the preparation of this work the author used Anthropic Claude to assist with drafting, language editing and code review. After using this tool/service, the author reviewed and edited the content as needed and takes full responsibility for the content of the publication.

---

## Appendix A. Taxonomy detail and statutory mapping

**Table A1.** Statutory mapping used by the code (`voicedeid/schema.py`) and the evaluated gold items.

| Category (code) | Korean term | Legal basis (as recorded in code) | Subtype labels in evaluation |
|---|---|---|---|
| `personal_info` | 개인정보 | PIPA Art. 2 (information that identifies a specific individual by name, address, telephone number, etc.) | name, phone, address, workplace, family, rare_event, rare_event_open |
| `unique_id` | 고유식별정보 | PIPA Enforcement Decree Art. 19 (resident registration, passport, driver's licence, foreigner registration numbers); currently only rrn is detected | rrn |
| `credit_info` | 개인신용정보 | Credit Information Act Art. 2(1-3)(d) (insurance contract type, period, premium and claim/payment information) | card, account, premium, payout, amount (income and loan amounts), loan |
| `medical` | 병력정보 | PIPA Art. 23 (health information); Credit Information Act Art. 33(2) (disease and injury information) | disease, surgery, medication, test |

The taxonomy is applied to Korean scripts and speech in both digit and verbal-numeral forms. The mapping is a motivation for metric design and is not a legal opinion or a compliance certification.

## Appendix B. Artifact, hash and tag inventory

**Table B1.** Main runs recorded at protocol tag `main-protocol-v1` (commit `8cb37a9`). All five runs had `verify ok: true`, `recompute` matched, `dirty=false` and `untracked_files=0`.

| run | role | raw rows | raw errors | embedding rows | runtime (KST) | elapsed |
|---|---|---:|---:|---:|---|---:|
| `zeroth_s2_a090` | Zeroth EER α 0.90 | 456 | 0 | 456 | 2026-12-20 21:01:41–22:01:00 | 0:59:19 |
| `zeroth_s2_a080` | Zeroth EER α 0.80 | 456 | 0 | 456 | 2026-12-20 22:01:00–22:59:40 | 0:58:40 |
| `zeroth_s2_a070` | Zeroth EER α 0.70 | 456 | 0 | 456 | 2026-12-20 22:59:40–23:58:18 | 0:58:38 |
| `main_cpu_rule_v1` | main rule | 432 | 0 | 5,809 | 2026-12-20 23:58:18–2026-12-21 05:58:10 | 5:59:52 |
| `main_cpu_llm_v1` | main rule + LLM | 432 | 0 | 5,755 | 2026-12-21 05:58:10–12:12:25 | 6:14:15 |

All times are +09:00. The LLM model provenance in `main_cpu_llm_v1/manifest.json` is `gemma4:26b`, digest `001e5dafc3c77684c2307ebc6ab8e336e10c9b18eca52acf547d72fc83c3ca8c`, parameter size 25.2 B, quantisation Q4_K_M, metadata source `/api/show`, no metadata error. Verification commands are `python -m voicedeid.verify --run-dir runs\<run_id> --json` and `python scripts\recompute_metrics.py --run-dir runs\<run_id>`; analysis is generated by `python scripts\make_analysis_report.py --run-dir runs\<run_id>`. The archived evaluation records are built by `python scripts\make_archive.py` (raw.jsonl, embeddings.jsonl and analysis.md included when present; audio excluded).

## Appendix C. Synthetic example and LLM detector prompt

**Table C1.** Illustrative synthetic gold items and outcomes (all names and values are fictional; full dialogue text is regenerated by the fixed seed).

| dialogue / condition / item | Rule outcome | LLM outcome |
|---|---|---|
| `test_change_v2_p0_004 / C / credit_info·premium` | "월 보험료는 7만 5천 원이 그대로 나가고 있어요." (leaked) | "월 보험료는 그대로 나가고 있어요." (removed) |
| `test_change_v2_p0_014 / D1 / medical·surgery` | "두 달 전에 항암치료 받아서 일하는 날이 줄었어요." (leaked) | "두 달 전에 받아서 일하는 날이 줄었어요." (removed) |
| `test_change_v2_p0_014 / D1 / unique_id·rrn` | rule local hypothesis `00010` (partial) | empty transcript (removed) |
| `test_change_v2_p0_014 / D2 / unique_id·rrn` | removed | `000101` (LLM-only leak) |
| `test_claim_v2_p1_021 / D2 / credit_info·premium` | removed | "월 보험료는 8만 5천원이에요." (LLM-only leak) |
| `test_coverage_v2_p0_008 / D1 / medical·test` | removed | "진단을 받고 CT 받았어요." (LLM-only leak) |

**LLM detector prompt (verbatim from `voicedeid/detect.py`, translated in brackets):**

```text
너는 보험 상담 전사문에서 비식별 대상 정보(개인정보·고유식별정보·개인신용정보·병력정보) 구간을 찾는 탐지기다.
아래 전사문에서 해당하는 표현을 모두 찾아 반드시 JSON 객체로만 답하라.
형식은 {"items":[{"text":"<전사문의 정확한 부분문자열>","category":"personal_info|unique_id|credit_info|medical"}]} 이다.
찾을 대상이 없으면 반드시 {"items":[]}라고 답하라. 설명이나 다른 글자는 쓰지 마라.

예시:
전사문: "성함은 홍길동이고 연락처는 010-1234-5678이며 당뇨병 진단을 받았습니다."
응답: {"items":[{"text":"홍길동","category":"personal_info"},{"text":"010-1234-5678","category":"personal_info"},{"text":"당뇨병","category":"medical"}]}

전사문:
{text}
```

The request sends this prompt with a JSON response schema (`items[].text`, `items[].category` in the four codes), `format` set to the schema, `stream: false`, `think: false`, `num_ctx: 8192`, `num_predict: 2048` and timeout 300 s to `http://localhost:11434/api/generate` on the Ollama-hosted `gemma4:26b`.

---

## References

[1] Republic of Korea, Personal Information Protection Act, Act No. 21445 (current as of 11 September 2026). https://www.law.go.kr (accessed 23 December 2026).
[2] Republic of Korea, Enforcement Decree of the Personal Information Protection Act, Art. 19 (unique identifiers). https://www.law.go.kr (accessed 23 December 2026).
[3] Republic of Korea, Credit Information Use and Protection Act, Arts. 2 and 33. https://www.law.go.kr (accessed 23 December 2026).
[4] Personal Information Protection Commission (Republic of Korea), 가명정보 처리 가이드라인 [Guidelines for Processing Pseudonymised Information], March 2026. https://pipc.go.kr (accessed 23 December 2026).
[5] N. Tomashenko, X. Wang, E. Vincent, J. Patino, B. M. L. Srivastava, P.-G. Noé, et al., The VoicePrivacy 2020 Challenge: Results and findings, Comput. Speech Lang. 74 (2022) 101362. https://doi.org/10.1016/j.csl.2022.101362
[6] M. Panariello, N. Tomashenko, X. Wang, X. Miao, P. Champion, H. Nourtel, et al., The VoicePrivacy 2022 Challenge: Progress and Perspectives in Voice Anonymisation, IEEE/ACM Trans. Audio Speech Lang. Process. 32 (2024) 3477-3491. https://doi.org/10.1109/TASLP.2024.3430530
[7] N. Tomashenko, X. Miao, P. Champion, S. Meyer, X. Wang, et al., The VoicePrivacy 2024 Challenge Evaluation Plan, arXiv:2404.02677 (2024). https://arxiv.org/abs/2404.02677
[8] VoicePrivacy Challenge, The VoicePrivacy 2026 Challenge Evaluation Plan (Version 2.0), 2026. https://www.voiceprivacychallenge.org/vp2026/ (accessed 23 December 2026).
[9] N. Tomashenko, X. Miao, P. Champion, S. Meyer, M. Panariello, X. Wang, et al., The third VoicePrivacy challenge: Preserving emotional expressiveness and linguistic content in voice anonymization, Comput. Speech Lang. 100 (2026) 101988. https://doi.org/10.1016/j.csl.2026.101988
[10] I. Cohn, I. Laish, G. Beryozkin, G. Li, I. Shafran, I. Szpektor, et al., Audio De-identification - a New Entity Recognition Task, in: Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 2 (Industry Papers), 2019, pp. 197-204. https://doi.org/10.18653/v1/N19-2025
[11] J. Preiss, Automatic Named Entity Obfuscation in Speech, in: Findings of the Association for Computational Linguistics: ACL 2023, 2023, pp. 615-622. https://doi.org/10.18653/v1/2023.findings-acl.39
[12] P. Singh, C. Dzialo, J. Kim, S. Srivatsa, I. Bulu, S. Gadde, et al., RedactOR: An LLM-Powered Framework for Automatic Clinical Data De-Identification, in: Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 6: Industry Track), 2025, pp. 510-530. https://doi.org/10.18653/v1/2025.acl-industry.36
[13] E. Gouvêa, A. Dadgar, S. Jalalvand, R. Chengalvarayan, B. Jayakumar, et al., Trustera: A Live Conversation Redaction System, arXiv:2303.09438 (2023). https://arxiv.org/abs/2303.09438
[14] J. Qian, H. Du, J. Hou, L. Chen, T. Jung, X.-Y. Li, Speech Sanitizer: Speech Content Desensitization and Voice Anonymization, IEEE Trans. Dependable Secur. Comput. 18 (2021) 2631-2642. https://doi.org/10.1109/TDSC.2019.2960239
[15] B. Soh Hui Hui, X. Miao, X. Wang, SecureSpeech: Prompt-based Speaker and Content Protection, arXiv:2507.07799 (2025). https://arxiv.org/abs/2507.07799
[16] Z. Cui, H. Niu, W. Wu, H. Sun, S. Zhang, et al., Task-adaptive anonymisation enables privacy-preserving sharing of clinical speech data, arXiv:2611.11273 (2026). https://arxiv.org/abs/2611.11273
[17] S. Kacprzak, T. Thebaud, N. Dehak, Toward Complete Speaker Anonymization: a Streaming Cascaded System for Voice Privacy and PII Removal, arXiv:2610.39754 (2026). https://arxiv.org/abs/2610.39754
[18] Y. Xiao, Y. Zhao, Z. Ma, S. Wang, K. Yu, J. Liao, et al., Anonymization, Not Elimination: Utility-Preserved Speech Anonymization, IEEE Trans. Audio Speech Lang. Process. 34 (2026) 2763-2773. https://doi.org/10.1109/TASLPRO.2026.3687016
[19] A. Golmakani, S. A. Hosseini, O. M. Bendali, E. Vincent, B. M. L. Srivastava, Acoustic token admixture for joint speaker and content anonymization, in: Interspeech 2026, 2026, pp. 6782-6786. https://doi.org/10.21437/Interspeech.2026-1949
[20] N. Tomashenko, X. Miao, E. Vincent, J. Yamagishi, Privacy attacks on voice anonymization systems: Overview and key findings from the First VoicePrivacy Attacker Challenge, Comput. Speech Lang. 102 (2027) 102036. https://doi.org/10.1016/j.csl.2026.102036
[21] L. Chen, W. Gu, K. A. Lee, W. Guo, Z.-H. Ling, Pseudo-Speaker Distribution Learning in Voice Anonymization, IEEE Trans. Audio Speech Lang. Process. 33 (2025) 272-285. https://doi.org/10.1109/TASLP.2024.3519879
[22] J. Yao, Q. Wang, P. Guo, Z. Ning, Y. Yang, Y. Pan, et al., MUSA: Multi-Lingual Speaker Anonymization via Serial Disentanglement, IEEE Trans. Audio Speech Lang. Process. 33 (2025) 1664-1674. https://doi.org/10.1109/TASLPRO.2025.3555115
[23] J. Yao, Q. Wang, P. Guo, Z. Ning, L. Xie, Distinctive and Natural Speaker Anonymization via Singular Value Transformation-Assisted Matrix, IEEE/ACM Trans. Audio Speech Lang. Process. 32 (2024) 2944-2956. https://doi.org/10.1109/TASLP.2024.3407600
[24] Y. A. Wubet, K.-Y. Lian, Speaker Anonymization for Voice Biometrics Protection Using Voice Conversion and Multi-Target Speaker Voice Fusion, IEEE Trans. Inf. Forensics Secur. 20 (2025) 6046-6057. https://doi.org/10.1109/TIFS.2025.3577023
[25] R. Wang, L. Chen, K. A. Lee, Z.-H. Ling, Asynchronous Voice Anonymization by Learning From Speaker-Adversarial Speech, IEEE Signal Process. Lett. 32 (2025) 1905-1909. https://doi.org/10.1109/LSP.2025.3563306
[26] L. Chen, C. Guo, R. Wang, K. A. Lee, Z.-H. Ling, Any-to-Any Speaker Attribute Perturbation for Asynchronous Voice Anonymization, IEEE Trans. Inf. Forensics Secur. 20 (2025) 7736-7747. https://doi.org/10.1109/TIFS.2025.3592553
[27] Z. Zhang, S. Wang, G. Zhu, D. Zhan, J. Huang, Adversarial Perturbation Prediction for Real-Time Protection of Speech Privacy, IEEE Trans. Inf. Forensics Secur. 19 (2024) 8701-8716. https://doi.org/10.1109/TIFS.2024.3463538
[28] X. Miao, R. Tao, C. Zeng, X. Wang, A Benchmark for Multi-Speaker Anonymization, IEEE Trans. Inf. Forensics Secur. 20 (2025) 3819-3833. https://doi.org/10.1109/TIFS.2025.3556345
[29] K. A. Lee, Z. Liu, L. Chen, Z.-H. Ling, Pinhole Effect on Linkability and Dispersion in Speaker Anonymization, IEEE Signal Process. Lett. 32 (2025) 4144-4148. https://doi.org/10.1109/LSP.2025.3624588
[30] X. Miao, Y. Zhang, X. Wang, N. Tomashenko, D. C. L. Soh, I. Mcloughlin, Adapting general disentanglement-based speaker anonymization for enhanced emotion preservation, Comput. Speech Lang. 94 (2025) 101810. https://doi.org/10.1016/j.csl.2025.101810
[31] Y. Zhu, M. Imoussaïne-Aïkous, C. Côté-Lussier, T. H. Falk, On the Impact of Voice Anonymization on Speech Diagnostic Applications: A Case Study on COVID-19 Detection, IEEE Trans. Inf. Forensics Secur. 19 (2024) 5151-5165. https://doi.org/10.1109/TIFS.2024.3390990
[32] X. Ma, R. Zhang, J. Wei, X. Lu, J. Xu, L. Zhang, et al., Self-distillation-based domain exploration for source speaker verification under spoofed speech from unknown voice conversion, Speech Commun. 167 (2025) 103153. https://doi.org/10.1016/j.specom.2024.103153
[33] B. K.C., R. Rajan, Voice mimicry assessment using score level fusion of augmented speaker embeddings using Siamese Network framework, Speech Commun. 186 (2027) 103503. https://doi.org/10.1016/j.specom.2026.103503
[34] J. Patino, N. Tomashenko, M. Todisco, A. Nautsch, N. Evans, Speaker Anonymisation Using the McAdams Coefficient, in: Interspeech 2021, 2021, pp. 1099-1103. https://doi.org/10.21437/Interspeech.2021-1070
[35] J. Williams, K. Pizzi, P.-G. Noe, S. Das, Exploratory Evaluation of Speech Content Masking, arXiv:2401.03936 (2024). https://arxiv.org/abs/2401.03936
[36] F. Teixeira, K. Pizzi, R. Olivier, A. Abad, B. Raj, I. Trancoso, Exploring features for membership inference in ASR model auditing, Comput. Speech Lang. 95 (2026) 101812. https://doi.org/10.1016/j.csl.2025.101812
[37] S.M. Kim, D.E. Park, D.S. Choi, Comparison of Korean speech de-identification performance of speech de-identification model and broadcast voice modulation, J. Korean Inst. Smart Media 12(2) (2023) 56–65. https://doi.org/10.30693/SMJ.2023.12.2.56
[38] S.-H. Oh, S.-M. Lee, H.-J. Lee, H.-M. Lee, J.-H. Oh, 음성 비정형데이터 재식별 가능성 검증에 관한 연구 [A study on the verification of re-identifiability of voice unstructured data], J. Korea Inst. Inf. Secur. Cryptol. 35(1) (2025) 157. https://doi.org/10.13089/JKIISC.2025.35.1.157
[39] J.M. Kim, D.-h. Min, J.-y. Ha, W.I. Lee, 음성 내 개인정보 보호를 위한 민감 정보 탐지 및 마스킹 시스템 [Sensitive information detection and masking system for speech privacy preservation], IEMEK J. Embed. Syst. Appl. 21(5) (2026) 357. https://doi.org/10.14372/iemek.2026.21.5.357
[40] J. Pohlhausen, F. Nespoli, J. Bitzer, Towards privacy-preserving conversation analysis in everyday life: Exploring the privacy-utility trade-off, Comput. Speech Lang. 95 (2026) 101823. https://doi.org/10.1016/j.csl.2025.101823
[41] B. Desplanques, J. Thienpondt, K. Demuynck, ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification, in: Interspeech 2020, 2020, pp. 3830-3834. https://doi.org/10.21437/Interspeech.2020-2650
[42] VoicePrivacy Challenge, VoicePrivacy Attacker Challenge — attacker definitions (ignorant, lazy-informed, semi-informed), A42, 2026. https://www.voiceprivacychallenge.org/attacker/docs/A42.pdf (accessed 23 December 2026).
[43] rany2, edge-tts (software), 2026. https://github.com/rany2/edge-tts (accessed 23 December 2026).
[44] Open Speech and Language Resources, Zeroth-Korean Speech Corpus (SLR40), 2018. https://openslr.org/40 (accessed 23 December 2026). Licence: CC BY 4.0.
[45] SYSTRAN, faster-whisper (software), 2026. https://github.com/SYSTRAN/faster-whisper (accessed 23 December 2026).
[46] A. Radford, J.W. Kim, T. Xu, G. Brockman, C. McLeavey, et al., Robust Speech Recognition via Large-Scale Weak Supervision, arXiv:2212.04356 (2022). https://arxiv.org/abs/2212.04356
[47] Ollama, Ollama (software), 2026. https://ollama.com (accessed 23 December 2026).
[48] M. Ravanelli, T. Parcollet, P. Plantinga, A. Rouhe, S. Cornell, et al., SpeechBrain: A General-Purpose Speech Toolkit, arXiv:2106.04624 (2021). https://arxiv.org/abs/2106.04624
[49] M. Baas, B. van Niekerk, H. Kamper, Voice Conversion With Just Nearest Neighbors, in: INTERSPEECH 2023, 2023, pp. 2053-2057. https://doi.org/10.21437/Interspeech.2023-419
[50] J. Li, W. Tu, L. Xiao, FreeVC: Towards High-Quality Text-Free One-Shot Voice Conversion, arXiv:2210.15418 (2022). https://arxiv.org/abs/2210.15418
