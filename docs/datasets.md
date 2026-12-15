# Training, validation and new dataset provenance

All numbers here refer to specific **training manifests**, not to pretraining the public model. The base Cohere model's upstream training data is not independently auditable.

## V7: approved, reviewed training manifest

| Source | Train rows | Validation rows | Role and restrictions |
| --- | ---: | ---: | --- |
| Original Skyrim NPC voiced dialogue | 6,170 | 318 | Natural game voices, names, dialects; **copyrighted game content; do not redistribute** |
| Live SkyrimNet conversation-log dialogue, re-voiced with Reverb and cloned character voices | 5,811 | 820 | Tagged audio–transcript pairs built from actual saved playthrough conversations; **private logs, generated audio and speaker metadata** |
| LibriSpeech general-English replay | 1,200 | 96 | Prevent regression on ordinary English; respect original upstream licensing |
| **Total** | **13,181** | **1,234** | Distinct frozen training/evaluation partitions |

The original Skyrim recordings and their subtitle pairs were extracted and filtered locally. **The Reverb corpus was built from SkyrimNet's saved dialogue logs of actual live gameplay**, not newly invented fantasy sentences. We selected the spoken NPC/follower/character lines from those conversation histories, cleaned unsupported audio tags and pathological or unsuitable utterances, and associated lines with available speaker/character labels. Reverb TTS rendered the selected text using cloned voice references; audio and its originating dialogue text were paired as **tagged training examples**, with speaker/character metadata when supported by the reference inventory. Speaker-to-voice mappings and synthesized samples were reviewed, while unresolved or untrustworthy matches were left out. Thus the *linguistic content and conversational distribution* came from actual play, although the audio was synthesized. **Neither the generated audio nor the private conversation logs, transcripts, reference voices or speaker mappings are released**. Training-weighted sampling was later varied during V8, but V8 did not introduce VCTK/FLEURS/EdAcc.

The PC frozen benchmarking manifest contains 4,417 recordings: **2,559 fresh** (1,408 recorded original Skyrim/DLC, 751 recorded voiced-mod and 400 LibriSpeech clips), **1,234 prior validation** (including 820 Reverb-cloned clips), **384 custom-name diagnostic/control**, and **240 noise/room-echo stress clips**. These categories are not a pooled training corpus. See the [full 13-group composition, speaker-label overlap and Scribe-by-source audit](benchmark-composition.md). Ten LibriSpeech reader IDs are disjoint from local train/eval; the 12 held-out game voice-type labels are **not** proof of 12 unique unseen human actors. The 96-term contextual-hint roster is fixed for the original CUDA comparisons and includes benchmark-related names; do not interpret it as an unseen, scene-specific hint generalisation test.

The selected V7 model was trained from the public 2B base with rank-32, alpha-64 decoder LoRA over 55 modules, through step 1100. Its SHA-256 and the full measured results are in [benchmark-2026-12-13.md](benchmark-2026-12-13.md).

For precise optimizer, LoRA, batch, learning-rate and curriculum settings across Nano, 2B V1 and V6–V8, see [the verified training recipe lineage](training-recipes.md). V6 warm-started 2B V1; V7 instead restarted from the original 2B base.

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

## December 15 public-data rank sweep ? separate lineage

The five stock-base rank-sweep adapters exclude original game audio and historical cloned audio from training. Their synthetic speech is newly regenerated using 28 VCTK references. See the [experiment report](2026-12-15-public-data-rank-sweep.md) and [licensing and provenance audit](2026-12-15-licensing-audit.md) for precise counts, upstream credits, scope and unresolved rights questions. The older V7?V9 provenance above does not describe this new sweep.
