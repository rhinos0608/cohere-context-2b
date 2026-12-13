# Cohere Transcribe 2B: V6–V8 evaluation and V7 production decision

**Snapshot:** 13 December 2026. **Selected model:** V7 epoch 2, step 1100, rank 32/alpha 64 adapter fused into the public 8-bit MLX 2B base, with the established adaptive contextual decoder and 205-term Nano-derived *private training counts*. V8 was an experiment, not a production promotion.

The [complete benchmark-composition and speaker-disjointness audit](benchmark-composition.md) accounts for all 4,417 clips. Within the 2,559 fresh primary examples: **1,408 original Skyrim/DLC**, **751 original voiced-mod**, and **400 LibriSpeech** clips. Only the latter has **10 independently held-out human reader IDs** verified against local training/validation; the 749 “unseen vanilla voice” clips cover **12 game voice-type labels** absent from training but represented in earlier validation. There is **no Reverb-generated audio in the fresh denominator**. The report also breaks Scribe V3's contextual gains down by source; the 400-reader-held-out LibriSpeech subgroup showed no improvement from hints.

## Benchmarks must not be conflated

1. **PC Windows/CUDA frozen suite:** 4,417 SHA-verified audio clips, of which 2,559 belong to the *fresh* primary subset. V6, V7 and V8 were evaluated on identical audio and reference manifests. Greedy (no hints), four-beam (no hints), and four-beam with the same **96 global terms** are distinct decoding settings. The fixed roster is stress-oriented and partly benchmark-derived, not genuine per-scene contextual vocabulary.
2. **Mac M1 Pro 8-bit MLX, 356 previously studied recordings:** real Skyrim dialogue, synthetic custom lines, LibriSpeech. Used for choosing decoder presets; not a newly blind benchmark.
3. **Mac M1 Pro 8-bit MLX, 364 paired recordings:** 308 deterministic verification, 44 enriched disagreements, 12 pathological-CUDA cases. Actual production-path comparison of V7 stock/adaptive/experimental fallback. Different from the full PC CUDA decoder.
4. API latency and model-only local inference are not comparable on equal terms.

### PC primary fresh subset (2,559 clips) — no hints

| Checkpoint | Greedy WER | 4-beam WER | 4-beam name recall |
| --- | ---: | ---: | ---: |
| 2B original base | 4.409% | 4.371% | 72.87% |
| Earlier 2B fine-tune | 3.559% | — | — |
| V6 | 3.349% | 3.285% | 86.69% |
| **V7 epoch 2** | **3.370%** | **3.298%** | **86.83%** |
| V8, unchanged uniform mix | 3.378% | 3.261% | 87.70% |
| V8, 62% original Skyrim mix | 3.391% | 3.325% | 87.34% |
| V8, narrow attention | 3.394% | 3.298% | 87.12% |
| V8, general → domain curriculum | 3.388% | 3.306% | 87.63% |

The unhinted V8 uniform branch improved 4-beam WER by **0.037 percentage points** over V7, a small difference. It did not demonstrate a sufficient improvement in the full decoding objective to replace the production-selected V7.

### Fixed 96-term CUDA contextual decoding: benefit versus damage

| Candidate | 4-beam no-hint WER | 4-beam hinted WER | Hinted name recall | Wrong hint insertions |
| --- | ---: | ---: | ---: | ---: |
| Original 2B | 4.371% | 4.028% | 81.55% | 10 |
| V6 | 3.285% | 6.170% | 91.61% | 25 |
| V7 epoch 2 | 3.298% | 4.931% | 91.39% | 31 |
| V8, uniform | 3.261% | 6.050% | 91.90% | 39 |
| V8, original speech weighted | 3.325% | 5.187% | 91.68% | 36 |
| V8, narrower attention | 3.298% | 5.821% | 91.53% | 38 |
| V8, general → domain | 3.306% | 6.521% | 91.90% | 39 |

Here, **wrong hint insertions** are the scorer's narrower `wrong_hint_insertions` metric (for V7, 31), whereas the README's **extra named-term occurrences** are `false_name_insertions` (for V7, 36). They are not interchangeable. The *original CUDA hint decoder* trades severe insertion/substitution errors for higher name recall on adapted checkpoints. Its WER and insertions must **not** be ascribed to the different, production-selected Mac MLX `adaptive` implementation.

ElevenLabs **Scribe V3** was evaluated on the **identical 2,559 fresh clips, same reference transcripts and same fixed list of 96 keyterms**. It scored **3.620% WER, 81.04% name recall without hints**, and **2.848% WER, 95.44% name recall, 93.39% custom-name recall with hints**; the latter had **21 false-name insertions** under the same aggregate scorer. Its keyterm-aware API is a different algorithm and environment from local CUDA four-beam or Mac MLX adaptive. The comparison is apples-to-apples in audio and scoring, not in decoding implementation. The API request plan reused `benchmark-v6/context_v7/plan.json` and the benchmark manifest hash `7337b24afe8d58c80d1a3dc5f57a467ba7c6396b73a1403d3e4fa761b71be223`.

### V8 recipe

The complete earlier Nano, 2B V1, experimental V2/V3, V6 warm-start, and V7 base-restart recipe history is recorded in [training-recipes.md](training-recipes.md). Note especially that V7 was **not** initialized from V6.

The three V8 branches were separate **550-step, one-epoch continuations from exactly the same V7 step-1100 adapter**, with effective batch 24, fresh AdamW, peak learning rate 1e-5, final 2e-6 and the same frozen evaluation data. Uniform retained the V7 training mixture; original-speech weighted sampled approximately 62% local Skyrim, 28% synthesized dialogue and 10% LibriSpeech; narrow attention adapted a smaller subset of final decoder-layer attention projections. A fourth study changed **sample order**: 1,200 LibriSpeech first, then 11,981 Skyrim-domain items without resetting optimizer or schedule. All branches passed the small LibriSpeech retention screening, but the full hinted benchmark did not support promotion. These are descriptive results from iterative model selection, not independent significance claims.

## Mac production path

### Previously studied 356 recordings

| Actual Mac model/preset | WER | Term hits | Custom hits | Strict extra-term clips | p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier adapted 2B + adaptive | 2.840% | 149/164 | 16/24 | 2 | 211 ms |
| V7 8-bit stock (no hints) | 3.096% | 140/164 | 16/24 | 1 | 200 ms |
| V7 + balanced | 2.630% | 156/164 | 20/24 | 3 | 233 ms |
| **V7 + adaptive, older counts** | **2.607%** | **155/164** | **21/24** | **1** | **234 ms** |

**Chosen:** V7 8-bit adaptive with older Nano-derived training-term counts. The V7-specific freshly derived frequency counts performed worse in calibration, so they were not selected. A 356-clip preset sweep is useful for choosing production settings but is not blind generalisation evidence.

### Expanded 364-clip matched Mac verification

| Path | WER | Hinted term hits | Strict extra-term clips | p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| V7 stock | 3.551% | 109/138 | 3 | 238 / 448 ms |
| **V7 adaptive** | **3.220%** | **134/138** | 14 | **286 / 597 ms** |
| Adaptive + repetition safeguard | 3.220% | 134/138 | 14 | 286 / 597 ms |
| Always-two-pass, replayed on paired results | 3.203% | 134/138 | 13 | ~529 ms median |

The extra repetition guard fired **0/364** times: CUDA's catastrophic loops did not reproduce in MLX. Always-two-pass saved one net word edit for nearly twice the latency, so neither change was promoted. On the **308-clip random verification slice alone**, stock WER was 2.431% and adaptive WER 2.513%, a caution against claiming universal accuracy improvement. The hinted 364-corpus contains targeted difficult cases and a fixed global roster.

The 8-bit fused V7 checkpoint has model SHA-256 `dca243373e93c1df67ca8518a87c2930eb7a2ff6c2140b870954700eb4aebdc2`. The original V7 LoRA adapter SHA-256 is `338788dd34f98e3b2a0d7f627ea5133ae678d70b3567c276dc783d42794a5804`. Private model bytes and counts are not stored here.

## Actual production configuration and rollback

SkyrimNet MultiProxy was verified with `SKYRIMNETPROXY_COHERE_MODEL=cohere-transcribe-2.0-8bit-v7-epoch2`, `SKYRIMNETPROXY_COHERE_V7_DECODER=adaptive`, `SKYRIMNETPROXY_MLX_STT=1`. At validation the worker and proxy returned successful real multipart transcriptions, and only V7 adaptive was selected. The earlier Nano route remains a fallback. Documented configuration/validation **does not assert the process is running now**; the repo does not auto-start the server or publish model artifacts.

## Follow-on research

The **V9 data expansion is a separate queued candidate** aimed at accent generalisation, noise/echo robustness and insertion restraint. VCTK, FLEURS, RIR/noise and EdAcc were **not** training data for V7/V8. See [datasets.md](datasets.md) for provenance and held-out boundaries. Checkpoints must be evaluated under the frozen 4,417-clip protocol and independent MLX production path before considering promotion.
