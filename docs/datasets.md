# Training, validation and new dataset provenance

All numbers here refer to specific **training manifests**, not to pretraining the public model. The base Cohere model's upstream training data is not independently auditable.

## V7: approved, reviewed training manifest

| Source | Train rows | Validation rows | Role and restrictions |
| --- | ---: | ---: | --- |
| Original Skyrim NPC voiced dialogue | 6,170 | 318 | Natural game voices, names, dialects; **copyrighted game content; do not redistribute** |
| Reverb-cloned synthetic Skyrim dialogue | 5,811 | 820 | Domain-specific pronunciation with varied cloned speakers; **private generated audio/text** |
| LibriSpeech general-English replay | 1,200 | 96 | Prevent regression on ordinary English; respect original upstream licensing |
| **Total** | **13,181** | **1,234** | Distinct frozen training/evaluation partitions |

The original Skyrim recordings and their subtitle pairs were extracted and filtered locally. Synthetic source text came from historical SkyrimNet conversations; cleaning removed unsupported audio tags and pathological utterances, and speaker/reference mappings and samples were reviewed. Synthetic audio and the source transcripts are **not** released. Training-weighted sampling was later varied during V8, but V8 did not introduce VCTK/FLEURS/EdAcc.

The PC frozen benchmarking manifest contains 4,417 recordings: **2,559 fresh** (main primary reporting), **1,234 prior validation**, **384 custom-name diagnostic/control**, and **240 noise/room-echo stress clips**. These categories are not a pooled training corpus. The 96-term contextual-hint roster is fixed for the original CUDA comparisons and includes benchmark-related names; do not interpret it as an unseen, scene-specific hint generalisation test.

The selected V7 model was trained from the public 2B base with rank-32, alpha-64 decoder LoRA over 55 modules, through step 1100. Its SHA-256 and the full measured results are in [benchmark-2026-12-13.md](benchmark-2026-12-13.md).

## V8 continuation experiments — no additional datasets

The four V8 branches continued from the same V7 step 1100 adapter, using the same 13,181-example base corpus. The three parallel experiments tested uniform replay, 62%/28%/10% original/synthetic/LibriSpeech mixing, and a narrow trainable-attention subset. The fourth tested general-first then domain ordering. All frozen held-out and diagnostic recordings remained evaluation-only.

## V9 pipeline (not part of V7 or V8)

At this documentation snapshot, a **separate, still queued** training candidate is being prepared from:

| Data | Intended use | Status / split |
| --- | --- | --- |
| [VCTK 16 kHz](https://huggingface.co/datasets/saeedzou/vctk-16khz) | English accents and real-speaker diversity | Three selected train shards downloaded and preprocessed: **9,491 training clips (27 speakers), 765 held-out clips (2 speakers), zero speaker overlap**, 9.36 training-audio hours |
| [FLEURS English US](https://huggingface.co/datasets/google/fleurs) | Additional natural speakers, general speech retention | Train archive and annotations downloaded; preprocessing/evaluation pending |
| [OpenSLR 28](https://www.openslr.org/28/) | Room response/noise augmentation for training only | Download / processing pending |
| [EdAcc](https://huggingface.co/datasets/edinburghcstr/edacc) | Separate conversational accent evaluation | One published validation shard downloaded; **never train on evaluation-only splits** |

Original dataset cards and licenses control downstream redistribution. VCTK and FLEURS are labelled CC BY 4.0 in the download manifest; review OpenSLR/EdAcc terms separately. Do not republish audio or transcript data from these sources within this code repository. A downloaded or preprocessed source is **not** evidence the candidate has trained on it.

V9 uses legacy training-only Skyrim/synthetic/LibriSpeech replay to resist forgetting. It checks deterministic manifests, protected benchmark-text exclusion, audio resampling to mono 16 kHz PCM, nonzero/finite signals, lengths and split isolation, general-English validation degradation, name recall and false contextual substitutions. No automatic checkpoint deployment is authorised.

## Publication and audit rules

Only code, non-sensitive model configuration, license pointers, aggregate metrics and methodology are stored in Git. Exclude all original Skyrim WAV/FUZ audio, extracted dialogue, cloned voices, generated audio, full train/eval manifestations with local paths, source-account history, token frequencies, per-clip recognizer outputs, credentials and model/adapter tensors. The raw materials and checkpoint hashes remain on the owner's local machines. No benchmark summary should imply that evaluation prompts were part of training.
