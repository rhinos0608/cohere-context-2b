# Public-data-only Cohere Transcribe 2B rank sweep

**Experiment date:** 15 December 2026  
**Run:** public-release-sensitivity-20261215 / english_rank_sweep  
**Base:** [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)

## Summary

This experiment tests whether public general-speech data plus synthetic SkyrimNet speech can adapt Cohere Transcribe 2B to Skyrim-domain language **without using original Skyrim game-audio recordings in training**.

The data audit records original_skyrim_train = 0 and original_skyrim_eval_only = true. The training mixture contains 17,816 examples (36.77 hours): 8,539 VCTK, 2,350 FLEURS, 1,200 LibriSpeech and 5,727 synthetic SkyrimNet examples.

This is not a claim of zero domain-specific data: synthetic SkyrimNet speech remains part of the training mixture. It is a claim that original game-audio recordings were not required in the training manifest. The original Skyrim material remains evaluation-only.

## Training recipe

All candidates start from the stock Cohere Transcribe 2.0 base and use the same recipe except for LoRA rank.

| Rank | Trainable parameters | Epochs | Steps |
|---:|---:|---:|---:|
| 64 | 14,155,776 | 2 | 1,486 |
| 96 | 21,233,664 | 2 | 1,486 |
| 128 | 28,311,552 | 2 | 1,486 |
| 192 | 42,467,328 | 2 | 1,486 |
| 256 | 56,623,104 | 2 | 1,486 |

Common configuration: 88 target modules; physical batch 4; effective batch 24; peak learning rate 2.2e-05; alpha/rank 2. The training queue completed ranks 64, 96, 128, 192, 256. No candidate was promoted and deployment was disabled.

## Training data and controls

| Source | Examples | Hours |
|---|---:|---:|
| VCTK | 8,539 | 8.32 |
| FLEURS | 2,350 | 6.67 |
| LibriSpeech | 1,200 | 4.02 |
| SkyrimNet synthetic speech | 5,727 | 17.75 |
| **Total** | **17,816** | **36.77** |

The audit records 28 speakers and quarantines 84 overlength examples (0.833 hours). Original Skyrim training count is zero. VCTK, FLEURS and LibriSpeech are identified as CC-BY-4.0 in the run audit. The [dated licensing and provenance audit](2026-12-15-licensing-audit.md) records the available attribution, voice-reference evidence and remaining uncertainties; owner review is pending. No audio, transcripts or voice-reference files are included in this repository update.

## Primary evaluation

The primary fresh evaluation contains **2,559 clips and 37,539 words**, using the same frozen fresh subset described in the repository's existing benchmark documentation. It includes original Skyrim/DLC audio, originally voiced mod dialogue and clean LibriSpeech speech. Results are reported separately for raw decoding, four-beam decoding without hints and four-beam decoding with hints.

### Raw decoding

| Rank | WER ↓ | Name recall ↑ | Name precision | False name insertions |
|---:|---:|---:|---:|---:|
| 64 | 3.99% | 76.56% | 99.16% | 9 |
| 96 | 4.39% | 76.27% | 98.97% | 11 |
| 128 | 4.66% | 77.06% | 99.16% | 9 |
| 192 | 4.08% | 78.80% | 99.27% | 8 |
| 256 | 3.80% | 79.38% | 99.10% | 10 |

### Four-beam decoding, no hints

| Rank | WER ↓ | Name recall ↑ | Name precision | False name insertions |
|---:|---:|---:|---:|---:|
| 64 | 4.15% | 77.64% | 98.99% | 11 |
| 96 | 4.54% | 77.57% | 98.89% | 12 |
| 128 | 4.59% | 77.86% | 99.17% | 9 |
| 192 | 4.26% | 79.74% | 99.19% | 9 |
| 256 | 4.32% | 79.52% | 99.10% | 10 |

### Four-beam decoding, with hints (fixed +8)

| Rank | WER ↓ | Name recall ↑ | Name precision | False name insertions |
|---:|---:|---:|---:|---:|
| 64 | 5.97% | 84.52% | 97.17% | 34 |
| 96 | 4.63% | 84.52% | 97.50% | 30 |
| 128 | 4.64% | 84.66% | 97.66% | 28 |
| 192 | 4.50% | 86.18% | 98.02% | 24 |
| 256 | 4.53% | 85.82% | 97.69% | 28 |

### Checkpoint-specific contextual bias calibration

Completed on 15 December 2026 (08:29:50 UTC). A frozen 100-clip validation panel (48 positive, 52 negative) compared the matched no-hint control (0) and strengths +2 through +12, using four beams. The selected strength for each rank was then evaluated on the same frozen 2,559-clip fresh benchmark. The original +8 operating point is retained for comparison.

| Rank | Selected bias | No-hint WER | +8 WER | Calibrated WER | Name recall | Custom recall | Name precision | False name insertions |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | +5 | 4.153% | 5.970% | 4.483% | 83.79% | 80.99% | 98.64% | 16 |
| 96 | +5 | 4.542% | 4.630% | 4.265% | 84.15% | 83.88% | 98.39% | 19 |
| 128 | +2 | 4.593% | 4.641% | 4.441% | 81.33% | 71.07% | 99.21% | 9 |
| 192 | +2 | 4.260% | 4.497% | 4.108% | 83.07% | 74.38% | 99.22% | 9 |
| 256 | +2 | 4.316% | 4.526% | 4.174% | 82.85% | 73.97% | 99.13% | 10 |

Calibration reduced WER and false name insertions relative to +8 for every rank, with some loss of recall. Rank 192 has the lowest calibrated WER; rank 96 has the highest calibrated name and custom-name recall. Rank 256 remains the lowest raw-WER candidate. The selected strengths are checkpoint-specific empirical settings, not a universal optimum. The panel is small, +1 was not tested, and the result does not establish that adapter capacity causes lower optimal bias. No checkpoint was promoted or deployed. These CUDA results do not establish equivalent MLX behavior.

### Held-out validation sets from the training run

| Rank | Local Skyrim WER | Local Skyrim name recall | SkyrimNet synthetic WER | Synthetic name recall |
|---:|---:|---:|---:|---:|
| 64 | 5.01% | 82.86% | 4.05% | 95.45% |
| 96 | 4.72% | 82.86% | 4.22% | 96.59% |
| 128 | 4.36% | 85.71% | 3.52% | 96.59% |
| 192 | 4.50% | 85.71% | 3.40% | 95.45% |
| 256 | 4.87% | 84.29% | 3.61% | 97.73% |

The full structured metrics, including subgroup results, false-insertion rates and rank-specific validation, are in the companion JSON report at benchmarks/reports/2026-12-15-public-data-rank-sweep.json.

## Comparison with the previously reported Skyrim-trained candidates

The existing repository benchmark reports the following raw, unhinted results on the matched 2,559-clip fresh subset:

| Checkpoint | WER | Name recall |
|---|---:|---:|
| Original 2B | 4.409% | 72.07% |
| V6 (trained with original Skyrim recordings) | 3.349% | 86.25% |
| V7 epoch 2 (trained with original Skyrim recordings) | 3.370% | 85.89% |
| V8 uniform continuation | 3.378% | 86.47% |

The public-data-only candidates should be interpreted against those figures using the **raw** table above. The point of this experiment is the data requirement, not to claim that every metric already matches the earlier Skyrim-trained checkpoints. A candidate can improve WER while still trailing on name recall. Hint-assisted results are a different operating point and must not be mixed with the raw leaderboard.

## Current status

- Queue status: complete.
- Completed benchmark ranks in summary: 64, 96, 128, 192, 256.
- Final queue rank/mode: — / —.
- Recorded failures: {}.
- Bias matrix: complete (60 validation configurations; five full-benchmark reruns).
- No deployment or model promotion.

## Licensing and release note

The [licensing and provenance audit](2026-12-15-licensing-audit.md) documents upstream credits, the final VCTK reference regeneration, the Reverb/Higgs license analysis, and incomplete historical dialogue-provider and speaker-consent evidence. The adapters remain staged in a **private Hugging Face repository** pending owner audit; no final adapter license or public release has been authorized.

The code repository remains MIT-licensed as stated in its existing LICENSE file. The base model is governed by its upstream Apache-2.0 licence. This report does not assign a separate licence to the trained adapters.
