# Frozen benchmark composition and speaker-disjointness audit

**Audit date:** 13 December 2026. The authoritative evaluation is the SHA-256-verified 4,417-recording manifest at `C:\tools\cohere-2b\benchmark-v6\manifest.json` (manifest hash `7337b24afe8d58c80d1a3dc5f57a467ba7c6396b73a1403d3e4fa761b71be223`). These are **audio clips**, not unique human speakers. Original source IDs, training transcripts, sound files and individual predictions remain private.

## The primary 2,559 fresh recordings

| Manifest group | Clips | Distinct speaker/voice labels | Audio provenance |
| --- | ---: | ---: | --- |
| `fresh_vanilla_seen_voice` | 650 | 79 | Original Skyrim/DLC recorded speech; all 79 voice-type labels present in the 6,170 local Skyrim training recordings |
| `fresh_vanilla_unseen_voice` | 749 | 12 | Original Skyrim/DLC recorded speech; none of the 12 voice-type labels present in local Skyrim training |
| `fresh_vanilla_rare_terms` | 9 | 5 | Original Skyrim/DLC rare-name/term recordings; all five voice-type labels already present in local Skyrim training |
| `fresh_mod_original` | 560 | 8 | Originally recorded voiced-mod dialogue, distinct from Reverb synthesis |
| `fresh_mod_custom_names` | 191 | 6 | Originally recorded voiced-mod lines targeting custom names; six labels overlap the eight mod voice types above |
| `fresh_librispeech_clean` | 400 | **10 independent LibriSpeech reader IDs** | Real human audiobook speech, not Skyrim or synthesized |
| **Fresh primary total** | **2,559** | **109 unique *labels*, not 109 verified human speakers** | **1,408 original Skyrim/DLC + 751 original mod recordings + 400 LibriSpeech** |

The 2,559 fresh recordings contain **1,219 vocabulary-positive clips** and **1,340 vocabulary-negative clips** under the benchmark's name-target scoring. Their transcriptions and source paths were checked for exact normalized text/path overlap against the inventoried local training/validation/legacy benchmark inputs; the hash-verified audio clips in these groups are distinct. No Reverb-cloned synthetic dialogue is included in the fresh natural-speech denominator.

## Speaker-disjointness: what can actually be supported?

The *local fine-tune* used **6,170 original Skyrim clips from 113 recorded voice-type labels**, **5,811 Reverb-cloned SkyrimNet examples carrying 285 distinct character/speaker metadata labels**, and **1,200 LibriSpeech examples from 22 reader IDs**. These are different kinds of labels and **must not be summed as verified unique human actors**.

- **749 clips, 12 held-out vanilla voice types:** the 12 labels do not occur in the original Skyrim *training* rows. But **all 12 appear in the previously held-out 318-clip original-Skyrim validation subset**. A Skyrim voice-type folder is an engine classification, not an independently verified voice-actor ID: a single actor can contribute multiple categories. Therefore this supports *held-out training voice categories*, **not** 12 verified never-heard human speakers or an entirely blind evaluation.
- **650 clips, 79 previously trained vanilla voice types:** all 79 labels occur in original Skyrim training. The additional nine rare-term clips use five of the previously trained labels.
- **751 voiced-mod clips, 8 voice labels:** none of these labels are in original Skyrim training, but characters from these mods also appear among the **Reverb-cloned character/speaker entries used in 2B training**. We have not established an actor- or reference-voice-disjoint split for these eight voices. Don't label this entire category as unseen speaker audio.
- **400 LibriSpeech clips, 10 reader IDs:** all ten are absent from the **22 LibriSpeech training reader IDs** and from the **three LibriSpeech validation reader IDs**. This is the only part of the primary suite with a verified independent *human reader ID* holdout relative to the local fine-tune. We cannot audit what the public Cohere or Scribe base models encountered during their original pretraining.

Thus **10 verifiably held-out human reader IDs (400 clips)** and **12 held-out original-game *voice-type labels* (749 clips)** are different statements with different evidential strength. The word “unseen” in manifest group names always refers to local fine-tune training labels, not a guaranteed never-heard actor or pretrained-model holdout.

## The other 1,858 benchmark recordings

| Role | Manifest group | Clips | Source |
| --- | --- | ---: | --- |
| Previous validation | `validation_local-skyrim` | 318 | Real original Skyrim game speech |
| Previous validation | `validation_skyrimnet-synthetic` | 820 | **Reverb-cloned audio** based on real SkyrimNet live-play conversation logs |
| Previous validation | `validation_librispeech` | 96 | Real LibriSpeech speech |
| Targeted diagnostics | `diagnostic_custom_name` | 192 | Generated matched custom-name test sentences |
| Targeted diagnostics | `diagnostic_custom_control` | 192 | Generated name-negative control pairs |
| Acoustic stress | `stress_noise_10db` | 120 | Audio with noise applied; not independent new human speakers |
| Acoustic stress | `stress_room_echo` | 120 | Audio with room echo applied; not independent new human speakers |
| **Additional groups** | | **1,858** | **1,234 prior validation + 384 diagnostics + 240 stress** |
| **Total** | | **4,417** | **Primary results always reported on fresh 2,559 subset** |

## Scribe V3 comparison: contextual hints by source

ElevenLabs Scribe V3's no-hint and keyterm runs were scored on the **same audio and references**, and its hinted run used the **same 96-term roster** as the 2B CUDA contextual experiment. The following WER values are within-group and can be compared row-wise; do not pool them with the separate 356- or 364-clip Mac MLX tests.

| Fresh subset | Clips | Scribe no-hints WER | Scribe fixed 96-keyterms WER | Scribe name recall without / with keyterms |
| --- | ---: | ---: | ---: | ---: |
| Vanilla seen voice type | 650 | 2.310% | **1.929%** | 94.03% / 98.29% |
| Vanilla held-out training voice type | 749 | 3.703% | **2.997%** | 81.65% / 90.21% |
| Vanilla rare term | 9 | 1.887% | 0.000% | 77.78% / 100.00%; too few clips |
| Voiced mod dialogue | 560 | 4.867% | **4.041%** | 81.30% / 96.48% |
| Voiced mod custom-name dialogue | 191 | 7.713% | **3.381%** | 50.48% / 95.19% |
| LibriSpeech disjoint readers | 400 | **2.134%** | 2.209% | No fixed name targets |
| **2,559 fresh total** | **2,559** | 3.620% | **2.848%** | 81.04% / 95.44% |

On those same 400 LibriSpeech clips, the selected 2B V7 greedy/no-hint path recorded **1.716% WER**, while its aggressive CUDA 96-term hinted path recorded **2.955%**. Neither system's hint results establish an improvement for general unseen-speaker English. Conversely, Scribe's gains on the 749 held-out *game voice-type* clips and 191 mod custom-name clips provide much more specific evidence of contextual-name benefit than the 2,559-clip aggregate alone. **No 2,559-clip Nano-with-hints benchmark was run**: Nano's contextual decoder tests used a different matched 356-clip Mac suite.

## Audit method and limitations

Counts were recomputed from the frozen manifest's `rows[].group` and `rows[].speaker` fields and compared against the **train/eval split** in the V7 dataset manifests, not inferred from WER summaries. Training and validation overlaps were checked separately; original-game voice types, mod voice labels, cloned Reverb character metadata, and LibriSpeech reader IDs are not interchangeable. The held-out original game group had **zero overlap with original-game training voice-type labels**, and all **12** labels occurred in previous original-game validation. The LibriSpeech fresh reader IDs had **zero overlap** with local LibriSpeech train and validation.

Audio-level uniqueness and exact-text/source-path exclusions reduce leakage, but synthetic voice identity, actor overlap, prior validation exposure and undisclosed *base-model pretraining* prevent stronger independence claims. Match evaluation membership and scoring first, then evaluate model and decoder differences separately. See [full benchmark results](benchmark-2026-12-13.md) and [training recipes](training-recipes.md).
