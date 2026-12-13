# Cohere Context 2B

Cohere Context 2B improves transcription of unfamiliar names by giving [Cohere Transcribe 2](https://huggingface.co/CohereLabs) a list of words to consider while decoding. It runs locally on Apple Silicon with [MLX](https://github.com/ml-explore/mlx). The list can change for every recording, without changing the model's weights.

I built the original [Cohere Context Nano](https://github.com/rhinos0608/cohere-context) decoder for SkyrimNet. The 2B version extends the same approach to a larger speech model, with a separate fine-tuning and evaluation history. Names such as `Vaelthar`, `Brynjolf` and `Kynesgrove` can be supplied as context alongside a recording. The model still decides what was actually spoken.

The current SkyrimNet configuration uses a privately fine-tuned **V7 epoch-2** 2B checkpoint, converted to 8-bit MLX, with the `adaptive` decoder. This repository provides the decoder and server code, **not the adapted weights or training counts**. You can also use it with the original public 2B checkpoint.

## Quick start

You'll need an Apple Silicon Mac, Python 3.10 or later, and Git. The package uses MLX 0.32.5 and mlx-audio 0.6.10.

```sh
git clone https://github.com/rhinos0608/cohere-context-2b.git
cd cohere-context-2b
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[server]'

# Original public 2B weights; no private checkpoint required
cohere-context-2b-server \
  --model mlx-community/cohere-transcribe-2.0-8bit \
  --preset balanced --port 8096
```

The initial launch downloads the public 8-bit model if it isn't cached. Subsequent launches can reuse it. In another terminal, verify that the local worker is ready:

```sh
curl http://127.0.0.1:8096/health
```

### Try a name

Record a short audio clip, then send expected names through the `hotwords` field:

```sh
curl http://127.0.0.1:8096/v1/audio/transcriptions \
  -F file=@speech.wav \
  -F 'hotwords=["Vaelthar","Brynjolf","Kynesgrove"]'
```

You can send a different list for every request. For a baseline, omit `hotwords` or start the server with `--preset stock`. The server listens on localhost and does not provide authentication; don't expose it directly to the internet.

If you already have the private, **fused V7 8-bit MLX checkpoint** and the corresponding term frequencies:

```sh
cohere-context-2b-server \
  --model /path/to/cohere-transcribe-2.0-8bit-v7-epoch2 \
  --preset adaptive \
  --training-counts /private/path/to/training-counts.json \
  --port 8096
```

The standalone server won't alter SkyrimNet's configuration. Its optional `--adapter` loader expects **24 merged attention matrices** from an older experiment; it cannot directly load the V7 rank-32 LoRA tensors, which were fused into the model before MLX deployment.

## Choose a decoder

| Preset | Behaviour |
| --- | --- |
| `stock` | Original generation without hint bias |
| `balanced` | Moderate contextual bias; a sensible starting point for public 2B |
| `recall` | Stronger bias that recovers more names but risks more substitutions |
| `precision` | Compares hinted edits with an unhinted hypothesis |
| `adaptive` | Uses per-name training frequencies; **selected for the private V7 checkpoint** |

Context is a score adjustment, not a forced transcription. Increasing bias helps some unfamiliar names and harms some ordinary speech. `adaptive` requires a real training-frequency JSON file; it will not invent one.

## Benchmark results

We benchmarked Nano, 2B and the successive 2B checkpoints against a frozen set of **4,417 recordings**. The primary score comes from **the same 2,559 fresh recordings** for every checkpoint, including unseen game voices, modded dialogue, custom names and 400 clean LibriSpeech clips.

This table uses **raw, unhinted greedy decoding on Windows/CUDA** throughout. It compares what the models learned, *not* the separate Mac contextual decoder or different-sized evaluation sets.

| 2B checkpoint | WER (lower is better) | Name recall | Custom-name recall |
| --- | ---: | ---: | ---: |
| Original 2B | 4.409% | 72.07% | 37.19% |
| Earlier 2B fine-tune | 3.559% | 82.13% | 40.50% |
| V6 | **3.349%** | 86.25% | 60.74% |
| **V7 epoch 2 (selected)** | 3.370% | 85.89% | **63.64%** |
| V8 uniform continuation | 3.378% | **86.47%** | 62.81% |
| V8 original-speech weighted | 3.391% | 85.96% | 61.16% |
| V8 narrower attention | 3.394% | 85.96% | 61.98% |
| V8 general → domain curriculum | 3.388% | 86.18% | 61.57% |

The same frozen evaluation measured **5.195% WER for original Nano**, **4.366% for fine-tuned Nano**, and **3.620% for Scribe V3** without hints. Those comparisons use the same 2,559 clips and scoring, though Scribe runs through a hosted API and its latency shouldn't be treated as local inference time.

V6 narrowly leads in raw WER; V7 has the best custom-name recall among these 2B fine-tunes. V8's small changes in raw WER don't establish a convincing improvement. V7 remains the selected checkpoint because of its name performance and the separate, validated Mac decoding path, **not because it won every column**.

### The decoder on the actual Mac checkpoint

The production decoder was tested separately on **364 paired recordings**, all transcribed with the *same V7 8-bit MLX weights* and a fixed 96-term hint list. Of those, 308 were a deterministic verification sample, 44 were chosen for earlier disagreements, and 12 had caused repetition problems in a different CUDA decoder.

| V7 on the same 364 clips | WER | Expected terms recovered | Clips with extra listed terms | Median time |
| --- | ---: | ---: | ---: | ---: |
| Stock (no hints) | 3.551% | 109/138 | **3** | 238 ms |
| **Adaptive (selected)** | **3.220%** | **134/138** | 14 | 286 ms |

Adaptive recovered 25 more target terms and reduced overall edits on this particular set, but it also produced 11 more clips with extra listed terms. On the 308-clip random sample alone, stock slightly outperformed adaptive on WER (2.431% versus 2.513%); the benefit in the full 364 clips comes largely from the deliberately difficult, name-heavy cases. These scores should not be substituted into the **2,559-clip checkpoint table** above: the audio, hardware and decoding method differ.

Earlier 356-clip MLX preset experiments and CUDA four-beam tests are documented in the [full benchmark and production report](docs/benchmark-2026-12-13.md), rather than being combined into a single leaderboard. Neither a repetition safeguard nor an always-two-pass selector provided a worthwhile accuracy/latency trade-off on the Mac, so neither was deployed.

## Training data and model selection

V7's adaptation used **13,181 training recordings**: 6,170 recordings of original Skyrim voice dialogue, **5,811 recordings recreated from actual SkyrimNet conversations during live gameplay**, and 1,200 LibriSpeech general-English replay examples.

For those 5,811 recordings, the dialogue **wasn't generic fantasy text generated for a TTS dataset**. It came from saved SkyrimNet conversation logs collected during real playthroughs, including character- and follower-specific exchanges. We extracted and cleaned the spoken lines, matched them to character/speaker identities where the logs and reference inventory supported it, and used **Reverb TTS with cloned character voices** to speak them. The result was a reviewed collection of **tagged audio–transcript pairs**: the logged dialogue as the target text, with corresponding synthesized speech and available speaker/character metadata. Unresolved mappings and unsuitable lines were excluded rather than invented. The goal was to train on the names, speech patterns and actual conversational context encountered in SkyrimNet, using more audio and voice variation than the original voiced game corpus could provide.

The synthetic audio is still generated speech, not independent recordings of people speaking live; cloned-voice artifacts and repeated linguistic patterns are potential biases. Its evaluation data and name-negative controls were held out. The four V8 continuations trained on different sampling or adaptation recipes from the V7 checkpoint; none replaced it.

The later V9 work introduces VCTK, FLEURS, room responses and EdAcc evaluation, but **those datasets were not used for V7 or V8**. See [dataset sources, splits and exclusions](docs/datasets.md) for details. This Git repository contains no private training audio, transcripts, speaker mappings or checkpoint tensors.

## How it works

The decoder maintains several candidate transcriptions using beam search. A prefix tree tracks partial matches against the supplied terms, giving plausible candidates a temporary score advantage. Complete names retain their bonus only at a word boundary; abandoned spellings lose it.

The `precision` method checks contextual edits against an unhinted transcription. `adaptive` varies each term's reward according to its frequency in the model's adaptation data. These checks reduce some errors, but they cannot prove that a rare word was spoken.

The production 2B weights adapt 55 decoder modules at rank 32, then fuse the update into an 8-bit MLX checkpoint. The weights are separate from this library, and the original public base still works without them.

## Tests and limitations

```sh
python -m unittest discover -s tests -v
```

Unit tests cover hint parsing and decoder decisions. The frozen benchmark references and full private training manifests are not distributed, so the published aggregate results are not independently reproducible from this checkout alone. The Mac evaluations use a deliberately crowded hint list; actual scene-specific rosters can behave differently.

The code is released under [MIT](LICENSE). Upstream model weights, game recordings and external datasets retain their own licenses. This is an independent project, unaffiliated with Cohere or Bethesda.
