# Verified training recipes: Nano through 2B V8

These are the **executed, locally recorded** fine-tuning recipes, not claims about Cohere's original pretraining. Cross-generation WER comparisons should use the same frozen 2,559-clip evaluation, not the different validation subsets below. Earlier experiments that never produced an accepted final model are distinguished from selected checkpoints.

## Nano V1

**Base and data:** original Transcribe 2 Nano, 7,370 training items (6,170 Skyrim voices and 1,200 LibriSpeech); 414 held-out validation items (318 Skyrim and 96 LibriSpeech). Of the Skyrim training clips, 4,974 were identified as terminology-bearing and 1,196 as ordinary dialogue.

**Parameters:** rank-16, alpha-32 LoRA on 24 Q/K/V/O self-attention and encoder-attention projections in decoder layers 1–3. Encoder, timestamps and other model components remained frozen. BF16 training; AdamW; LR peak 1e-4; weight decay 0.01; 20 warm-up steps and cosine decay to 20% of peak; effective batch 16 (physical 2 × accumulation 8); modest gain/noise augmentation. Two epochs attempted.

**Selection:** epoch 1, step 461. On the *small 96-Skyrim/48-Libri validation subset*, baseline Skyrim WER 5.34% and name recall 72.37%; epoch 1 3.87% / 90.79%; epoch 2 3.72% / 92.11%. But LibriSpeech WER rose 1.48% → 1.65% → **14.76%**. The epoch-2 model was rejected for catastrophic general-English regression.

## 2B V1

**Base:** original 2B, trained separately from Nano with the same 7,370/414 dataset. Same rank-16 / alpha-32 concept, but 24 decoder attention projections in layers 5–7. Physical batch 1, accumulation 16 (effective 16), LR peak 1e-4, two epochs / step 922 selected. BF16, AdamW with warm-up/cosine and light gain/noise.

**Selection:** epoch 2: local Skyrim WER 4.29% at base, 3.16% epoch 1, 2.95% epoch 2, with recall 75.00% → 94.74% → 96.05%. Final LibriSpeech WER remained 1.22% on that original smaller validation suite. This is the selected early 2B V1 checkpoint that V6 later warm-started.

## 2B V2 and V3 — exploratory, not accepted generations

Both warm-started from **2B V1 epoch 2**, retaining rank-16/alpha-32 attention LoRA at layers 5–7, peak LR 3e-5 and effective batch 16. V2 scheduled 7,707 train / 448 eval examples with limited extra synthetic name-focused speech and oversampling; V3 scheduled 8,218 train / 495 eval examples, including 848 synthetic samples and additional custom-name emphasis. V2 stopped partway through its first planned epoch; V3 stopped after initial steps. Neither has a validated, accepted final checkpoint and neither should appear on the main benchmark leaderboard.

**V4/V5-era experiments** concerned synthesis and dataset recovery. The earlier speech synthesis plan was superseded by Reverb, with cloned character voices and transcriptions from **real, recorded SkyrimNet live-play conversation logs**. These labels do not identify additional completed, benchmark-selected 2B checkpoints in the surviving run files.

## 2B V6 — warm-started expansion

**Initialization:** deliberately loaded V1 epoch-2 adapter at step 922. The actual run log begins with WARMSTART v1 epoch2 step922.

**Data:** 13,181 train / 1,234 evaluation: 6,170 original Skyrim voice recordings, 5,811 tagged Reverb audio–transcript pairs based on actual logged SkyrimNet playthrough dialogue, and 1,200 LibriSpeech general-English replay. Reverb provided cloned speaker voices but did not invent the original dialogue text.

**Scope:** rank 16 / alpha 32, 24 attention projections at decoder layers 5–7; 737,280 trainable LoRA parameters.

**Schedule:** AdamW, LR peak 3e-5, warm-up 20 steps, cosine to 20% floor, weight decay 0.01, batch 1 × accumulation 16, one epoch / 824 steps, light gain/noise augmentation and gradient clipping. Completed checkpoint step 824, retention screened.

## 2B V7 — independent base restart and broader adaptation

**Initialization:** original 2B base, not V6. This matters: V7 was an independent recipe test, **not a continuation of V6**.

**Data:** exactly the same 13,181 training examples and 1,234 evaluation examples as V6.

**Scope:** rank 32 / alpha 64, 55 trainable modules across decoder layers 3–7: for each of five layers, Q/K/V/O of self-attention, Q/K/V/O of encoder attention, and MLP gate/up/down. Acoustic encoder remained frozen.

**Schedule:** AdamW weight decay 0.01, LR peak 3e-5, 40-step warm-up and cosine to 20% floor, 4 × 6 accumulation (effective batch 24), two epochs / steps 550 and 1100, gradient clip 1.0, 30% mild gain/noise. Unlike earlier trainers, the new implementation accumulated **loss weighted by the number of target tokens** and divided gradients by total token count. This avoids giving short and long transcripts equal weight just because they occupy one microbatch.

**Epoch 1** used nearly uniform sampling. **Epoch 2** reused the same dataset but drew from capped frequency- and error-aware training pools: for named groups approximately 70% uniform, 20% rarity-weighted and 10% mined hard examples; for unnamed groups approximately 90% uniform and 10% hard examples. A maximum of three exposures per item prevented uncontrolled oversampling. Hard-example mining used training-set greedy predictions, never frozen evaluation transcripts. Sampling labels were repaired without editing the target text or audio.

**Selection:** epoch 2, step 1100. Both epochs were evaluated with retention checks; the selected rank-32 adapter was fused into 8-bit MLX weights. The final decoder choice, adaptive with older Nano-derived name-frequency counts, was made separately using Mac inference comparisons.

## 2B V8 — controlled continuation experiments

Four independent branches **all** started from the same V7 step-1100 adapter. Each trained 550 additional steps, effective batch 24, peak LR 1e-5, warm-up 20, cosine to 2e-6, fresh AdamW at the start (weight decay 0.01), and the V7 augmentation. They retained the rank-32 / alpha-64 adapter structure unless explicitly narrowing which tensors were trainable.

| Branch | Controlled change |
| --- | --- |
| Control uniform | Same 13,181 examples, original source mix, an additional uniform pass |
| Original-speech weighted | 62% real Skyrim / 28% Reverb SkyrimNet / 10% LibriSpeech |
| Narrow attention | Only final decoder layers 5–7 attention LoRA trainable; full V7 weights retained at inference |
| General → domain | First 1,200 LibriSpeech examples for 50 steps, then 11,981 Skyrim and Reverb examples for 500 steps; no optimizer or LR restart between phases |

All four passed the short general-English screening, but their matched frozen greedy, four-beam and fixed-96-hint evaluations failed to establish a better end-to-end production candidate than V7. **None was deployed.**

## V9 is not yet a benchmarked generation

The planned V9 candidate adds VCTK and FLEURS speech diversity, optional room impulse/noise augmentation, and independent EdAcc evaluation; those are **not V7/V8 training datasets**. At the time this recipe was first documented, V9 was queued awaiting dataset processing. Do not promote a future experiment into the historical results before complete checkpoints and protected evaluations exist.

## Evidence and limits

Numbers were checked against the saved Nano V1, 2B V1/V2/V3/V6/V7 config files, training logs, selected-candidate JSON, V7 sampling audit, V8 branch plans and frozen benchmark run records on the authorized PC. The public Git repositories retain aggregate recipes and research findings, **not copyrighted game audio, Reverb cloned voice data, individual transcripts, proprietary training labels, private model tensors or per-example evaluation outputs**.

See [the matched V6–V8 benchmark](benchmark-2026-12-13.md) and [dataset provenance](datasets.md).
