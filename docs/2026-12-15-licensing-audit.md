# Licensing and provenance review ? 2026-12-15

**Status: technical review completed where practicable; owner audit and release decision pending.** This is a technical assessment, not legal clearance or legal advice. No new adapter license is assigned by this document. The five experimental rank-sweep adapters remain private; this review does not authorize release, promotion, or deployment.

## Scope and evidence

This review covers the December 15 English rank sweep (R64, R96, R128, R192, R256), not the earlier Nano, V6?V9 or other separately published checkpoints. The staged files are standalone LoRA-style tensors, configs and aggregate benchmark reports, not merged base weights or a speech corpus. The R256 configuration records stock Cohere Transcribe 2.0 initialization (unmodified_stock_base_zero_delta), 88 decoder modules, two epochs and 1,486 steps. All five candidates share the same source mixture. Earlier game-trained checkpoints are not inherited.

| Training source | Eligible rows | Hours | Recorded license / provenance |
|---|---:|---:|---|
| VCTK 16 kHz | 8,539 | 8.32 | CC BY 4.0 |
| FLEURS en_us | 2,350 | 6.67 | CC BY 4.0 |
| LibriSpeech train-clean-100 | 1,200 | 4.02 | CC BY 4.0 |
| SkyrimNet synthetic speech | 5,727 | 17.75 | Historical generated dialogue, newly synthesized using VCTK references |
| Total | 17,816 | 36.77 | Original Skyrim audio: zero training rows |

The preparation pipeline regenerated 5,811 synthetic utterances and quarantined 84 overlength examples. The 28-reference inventory is isolated from old game-voice references. The code verifies audio/text hashes and reference metadata, prevents historical synthetic audio from entering the final manifest, and checks protected evaluation audio paths and normalized text. Independent ASR recheck of the new regeneration was waived by the owner; integrity checks are not evidence of perfect alignment or rights clearance.

Recorded source manifest SHA-256: `a75b66c0d522a5deb6cd2fa1ab846a230b119a26a99d26222dda5762c4588384`.
Recorded sampling plan SHA-256: `31661ccb4917584219995a5a71b0b122139061dd959496fbc246c8113fdefb49`.
Recorded frozen benchmark SHA-256: `7337b24afe8d58c80d1a3dc5f57a467ba7c6396b73a1403d3e4fa761b71be223`.

Evidence inspected on the training machine: staged model card and rank configuration; experiment data_audit.json and input_hashes.json; english_rank_sweep/prepare.py; open_voice_regeneration/synthesize.py, synthesis_status.json, regeneration_plan.final.json (sample), references.final.json (all 28 records); historical corpus extraction and audit documentation. Recorded hash agreement was checked; every source audio file and the full training manifest were not independently rehashed during this review. Private paths, raw logs, reference audio, individual reference mappings and transcripts are intentionally omitted from this publication.

## Upstream credits and licenses

| Resource / role | Attribution and source | Terms |
|---|---|---|
| Base ASR | Cohere and Cohere Labs, [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| VCTK v0.92 | Junichi Yamagishi, Christophe Veaux, Kirsten MacDonald (2019), CSTR, University of Edinburgh, [dataset DOI](https://doi.org/10.7488/ds/2645), [upstream license](https://datashare.ed.ac.uk/bitstreams/956a1688-0b59-428c-8a2f-10837433dde3/download) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| VCTK training repack | [saeedzou/vctk-16khz](https://huggingface.co/datasets/saeedzou/vctk-16khz) | CC BY 4.0 |
| VCTK reference repack | [thelarryproject/vctk](https://huggingface.co/datasets/thelarryproject/vctk), recorded revision `0492fa00cf72afb16e753e95d0ec3439eebb07a6` | CC BY 4.0 |
| FLEURS | Google Research, Conneau et al., [FLEURS](https://huggingface.co/datasets/google/fleurs), [paper](https://arxiv.org/abs/2205.12446) | CC BY 4.0 |
| LibriSpeech | Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur, [OpenSLR 12](https://www.openslr.org/12/) | CC BY 4.0 |
| RIR/noise augmentation | [OpenSLR 28](https://www.openslr.org/28/), Ko et al., A Study on Data Augmentation of Reverberant Speech for Robust Speech Recognition | Apache 2.0 |
| TTS | Software Mansion AI Labs, [Reverb TTS](https://huggingface.co/software-mansion/Reverb-TTS); upstream OmniVoice acknowledged by Reverb | Code Apache 2.0; weights [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode) |
| Audio codec | Boson AI, [Higgs Audio v2 tokenizer](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer), [license](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer/blob/main/LICENSE); local prototype README identifies identical upstream files | Boson Community License, with referenced Meta Llama 3 terms |
| Gameplay dialogue source | [SkyrimNet](https://github.com/FatelessAI/SkyrimNet-GamePlugin), [current license](https://github.com/FatelessAI/SkyrimNet-GamePlugin/blob/main/LICENSE); Bethesda and respective mod authors for underlying game context | Mixed generated outputs; no blanket corpus license asserted |

Processing includes selection, filtering, transcript normalization/QA, conversion of audio to 16 kHz mono, gain/noise and licensed room-response augmentation where configured, and fresh rendering of the game-domain text using VCTK speaker references. These credits acknowledge sources; they do not claim that every downstream weight is an adaptation of each corpus, or license third-party rights beyond the applicable grant. MIT remains the license of the independent code repository. Apache 2.0 is a candidate adapter license subject to owner review; retain applicable upstream notices and license text if releasing.

## Reverb: use of weights versus generated audio

The model card applies CC BY-NC 4.0 to model weights, distinguishes the code license, and includes responsible-use guidance concerning speaker rights and synthetic speech. No separate output license or explicit condition making every model trained on its WAV outputs noncommercial was identified. Whether use of the weights themselves was noncommercial remains a separate, fact-dependent question under CC BY-NC; free distribution alone does not establish noncommercial purpose. The synthesis was undertaken in an experimental personal research context as described by the owner, not as an established commercial product. No Reverb parameters are incorporated into the ASR adapters. No automatic NC inheritance is asserted, nor is commercial clearance guaranteed. Preserve Reverb credit and evaluate intended commercial activity separately.

## Higgs: indirect synthesis dependency

The final synthesis used the original Reverb weights and Higgs Audio v2 tokenizer. The transcripts were pre-existing SkyrimNet gameplay dialogue. The codec contributed to the acoustic representation, but is not the source of the linguistic targets. ASR learns speech-to-text, not text-to-speech; no Higgs weights, codec latents, generation architecture or inference dependency are incorporated in the staged ASR adapter. An alternative TTS engine could serve the same data-preparation function. This is not intended to distill Higgs generative capabilities.

Section 1(b)(v) covers materials and their outputs/results used to improve another large language model. The dedicated ASR task supports the interpretation that this restriction does not apply; architecture alone does not determine the legal definition. Section 1(b)(i) separately covers distribution and naming of AI models made/improved using Higgs Materials. Unlike (v), the naming sentence does not expressly extend to outputs/results. A narrow interpretation therefore distinguishes indirect use of generated WAVs from training on the licensed materials themselves. A broader interpretation could include synthesis-mediated use; no licensor confirmation was obtained. Review the attribution/redistribution provisions, referenced acceptable-use policy and section 2 commercial threshold if relevant. The local prototype's asserted byte identity with the official codec was not independently checked. Residual contractual interpretation risk remains; no automatic renaming, license inheritance or prohibition is asserted. Voluntary methodological attribution is included above.

## VCTK reference purpose and consent

All 28 final reference records on the training machine were inspected: all identify CSTR VCTK v0.92, the same recorded Hugging Face snapshot, CC BY 4.0, original source filename and audio/transcript hashes. None contains a separate individual consent field. The University of Edinburgh's [2019 release](https://doi.org/10.7488/ds/2645) explicitly identifies speaker-adaptive speech synthesis and multi-speaker neural synthesis as intended applications; the earlier [2016 release](https://doi.org/10.7488/ds/1495) is consistent with this purpose. The official license is CC BY 4.0. The underlying [Voice Bank collection paper](https://doi.org/10.1109/ICSDA.2013.6709856) is relevant evidence of the collection context. Earlier review found secondary discussion of participant consent documentation, but the actual consent forms were not obtained; the exact wording is not established here.

The copyright grant is distinct from privacy, publicity, personality and other rights; see CC BY 4.0 section 2(b)(1). Reverb also asks users to obtain speaker consent and avoid impersonation. The intended research purpose and public licensing provide strong support for the reference use, but do not prove that every participant agreed to modern zero-shot voice cloning or all commercial third-party applications. No original consent forms or direct university confirmation were obtained; the pinned mirror was not independently matched against the original archive. No assertion of explicit per-speaker cloning consent is made.

The reference voices are used to render fictional dialogue as intermediate training inputs, not to represent statements as made by the real speakers or release a voice-generation capability. Reference recordings, synthesized audio and speaker mappings remain private. This materially reduces downstream exposure but does not eliminate the original-use question. Review is complete where practicable from available documentation; further clarification could be sought from CSTR, not by identifying individual participants.

## SkyrimNet dialogue and provider provenance

The corpus originated in ordinary recreational gameplay, before a research dataset was planned. Historical log extraction selected NPC spoken dialogue, excluded player-role lines and unspoken thoughts, and retained source paths, timestamps, source line numbers and text hashes locally. The owner confirms that dialogue came from a mixture of locally hosted, open-weight and proprietary models. Per-utterance model identifiers were transient in memory and were not retained; an exhaustive provider/model-to-utterance mapping and historical terms review cannot currently be established. The corpus is not represented as entirely human-authored, solely open-model-generated, public-domain, or licensed for arbitrary downstream uses.

Provider terms can distinguish restrictions on any AI training, LLM training, competing products or distillation. The intended ASR task is not generative model replication, but this does not automatically exempt all provider terms (particularly where a provider also offers ASR). If possible, reconstruct a provider/model inventory from historical usage and audit the relevant terms collectively; exact attribution may not be needed if all plausible terms allow the use. Do not invent missing identifiers. For future captures, record provider, model ID, revision, timestamp, request ID and applicable terms version.

No output ownership or blanket training prohibition was identified in the current SkyrimNet license during the review, but that license governs mod materials and has branding conditions; historical versions and actual provider agreements remain unverified. The project is independent and compatibility references do not imply affiliation. Fictional names and domain vocabulary are not equivalent to copying original dialogue; nevertheless protected expressive material may appear in generated text. Benchmark overlap filters do not prove absence of all protected expression. Do not rely on a blanket fair-use or text/data-mining exception, especially in Australia. No raw dialogue is being distributed.

## Evaluation and older checkpoints

Original Skyrim/DLC and voiced-mod audio is reserved for evaluation in this sweep. The frozen primary 2,559-clip set includes 1,408 game/DLC, 751 mod and 400 LibriSpeech clips. Historical cloned audio may also appear in held-out validation; it is not gradient-training input. Evaluation and bias calibration can inform model selection; do not imply zero influence. Local extraction/use of game and mod assets remains a separate rights question (see [Skyrim SE EULA](https://store.steampowered.com/eula/489830_eula_0?eulaLang=english)); no original recordings, transcripts or per-clip output are released here. Earlier game-trained models require separate review and are not cleared by this document.

## Owner audit checklist

- [x] Document stock-base lineage, final counts and historical-audio exclusion.
- [x] Record upstream attribution and distinguish code, weights, generated audio and downstream ASR.
- [x] Inspect all final reference records and original VCTK purpose/available license.
- [x] Record Reverb and Higgs license interpretations and limitations.
- [x] Disclose missing historical generating-model identifiers and incomplete provider review.
- [ ] Owner verify stated purpose and consider provider inventory / historical terms as practicable.
- [ ] Owner accept or resolve residual consent, Higgs interpretation and other third-party rights questions; obtain legal advice if warranted.
- [ ] Verify final release archive and any required upstream notices; decide adapter license.
- [ ] Explicit owner decision on public release; until then maintain private staging.

No unambiguous prohibition of the adapter release itself was established in the reviewed terms, but absence of an identified prohibition is not legal clearance. This review does not assign a final license, upload source data, alter model tensors, or authorize a public release.
