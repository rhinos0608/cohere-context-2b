# Cohere Context 2B

A separate experimental MLX project for **Cohere Transcribe 2 (2B)** and request-local contextual decoding. This is the 2B counterpart to [Cohere Context Nano](https://github.com/rhinos0608/cohere-context), with distinct evaluation and checkpoint provenance.

The main result so far is a **privately adapted V7 epoch-2** model, fused and quantized to 8-bit MLX, paired with the existing `adaptive` contextual decoder and a **private** Nano-derived frequency table. It is the selected SkyrimNet STT production configuration. The later V8 continuations were benchmarked but **not promoted**.

| Selected Mac MLX evaluation | Value |
| --- | ---: |
| 356-clip, adaptive WER | 2.607% |
| 356-clip, contextual term recall | 155/164 |
| 356-clip, strict extra-term clips | 1 |
| 356-clip, median decode latency | 234 ms |
| Separate 364-clip, adaptive WER | 3.220% |
| 364-clip, contextual term recall | 134/138 |
| 364-clip, median / p95 decode latency | 286 / 597 ms |

**These are different datasets.** The second contains selected difficult and diagnostic cases, so the WER figures are not directly comparable. The 364-clip corpus includes 308 deterministic verification examples, 44 enriched disagreements and 12 historically pathological CUDA clips.

See [full 2B benchmark and model-selection report](docs/benchmark-2026-12-13.md) and [data provenance](docs/datasets.md). The frozen Windows/CUDA study evaluated 4,417 clips, including 2,559 fresh clips, and is **not** the same production MLX decoder.

## Local setup

Requires Apple Silicon, a compatible MLX/MLX-Audio runtime, and local access to a 2B checkpoint. Model weights and training counts are **not** included.

```sh
git clone https://github.com/rhinos0608/cohere-context-2b.git
cd cohere-context-2b
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[server]'

# A BASELINE example (downloads the original public quantization, not our V7):
cohere-context-2b-server --model mlx-community/cohere-transcribe-2.0-8bit --preset balanced --port 8096

# If you already possess a privately fused 8-bit V7 checkpoint and frequency counts:
cohere-context-2b-server \
  --model /absolute/path/to/cohere-transcribe-2.0-8bit-v7-epoch2 \
  --preset adaptive --training-counts /private/path/to/training-counts.json \
  --port 8096
```

The loopback-only server exposes a compatible `/v1/audio/transcriptions` endpoint and accepts per-request `hotwords`. The `adaptive` preset requires verified term frequencies; do not invent or publish these counts. The public baseline **is not** the trained V7 checkpoint.

`cohere_context/adapter.py` is an optional legacy loader for **24 fully merged decoder attention projections**, *not* a direct loader for the V7's **55-module rank-32 LoRA A/B tensors**. The selected fused V7 model is supplied through `--model`. Do not attach the Nano adapter to the 2B model.

This repository does not automatically launch or change SkyrimNet. The production runtime, its private weights, adapter and metadata are separate from this code checkout.

## Scope, privacy and limitations

The 2B decoder reuses the validated Nano contextual-search architecture, adapted for the 2B MLX inference path. Custom-name boosting is a trade-off: overaggressive fixed hints can raise WER and false insertions. The best production path uses an existing adaptive policy rather than blindly increasing bias.

The repository distributes code, tests and aggregate evaluations only. It does **not** distribute Bethesda/Skyrim recordings or text corpora, Reverb synthesized speech, speaker mappings, benchmark per-clip hypotheses, private training metadata or model weights. Upstream weights have their own license, separate from this code's MIT license.

This is an independent project and is not affiliated with Cohere, Bethesda, or the data providers.
