# Cohere Context 2B

Cohere Context 2B improves transcription of unfamiliar names by giving [Cohere Transcribe 2](https://huggingface.co/CohereLabs) a list of words to consider while decoding. It runs locally on Apple Silicon with [MLX](https://github.com/ml-explore/mlx). The list can change for every recording, without changing the model's weights.

I built the original [Cohere Context Nano](https://github.com/rhinos0608/cohere-context) decoder for SkyrimNet. The 2B version extends the same approach to a larger speech model, with a separate fine-tuning and evaluation history. Names such as `Vaelthar`, `Brynjolf` and `Kynesgrove` can be supplied as context alongside a recording. The model still decides what was actually spoken.

The current SkyrimNet configuration uses a privately fine-tuned **V7 epoch-2** 2B checkpoint, converted to 8-bit MLX, with the `adaptive` decoder. This repository provides the decoder and server code, **not the adapted weights or training counts**. You can also use it with the original public 2B checkpoint.

## Transcribe a file with the public SkyrimNet adapters

If you have a recording and want to try the [five public adapters](https://huggingface.co/rhinos0608/cohere-transcribe-2b-skyrimnet-adapters), use [transcribe_skyrim.py](transcribe_skyrim.py). It prints an English transcript in your terminal. It runs independently of the Apple Silicon server and leaves your game settings alone.

### Install once

Use Python 3.12 and Git. From PowerShell on Windows, run

```powershell
git clone https://github.com/rhinos0608/cohere-context-2b.git
cd cohere-context-2b
py -3.12 -m venv .venv-asr
.\.venv-asr\Scripts\Activate.ps1
```

On Linux, clone the same repository and enter its folder, then use `python3.12 -m venv .venv-asr` and `source .venv-asr/bin/activate`.

Install [PyTorch](https://pytorch.org/get-started/locally/) in that environment using the command for your GPU and operating system. For CPU only, use `python -m pip install torch`. Then install the speech dependencies.

```sh
python -m pip install -r requirements-asr.txt
```

### Try a recording

Save a short English WAV or FLAC file as `sample.wav` in the repository folder. Try saying “Meet Brynjolf in Riften.” Run the first command to transcribe it and the second to compare the original model on the same audio.

```sh
python transcribe_skyrim.py sample.wav
python transcribe_skyrim.py sample.wav --base-only
```

The first run downloads the Cohere 2B base model and one adapter from Hugging Face. Allow several GB for the cache. Your audio stays local. The script checks the adapter and configuration against the release manifest, mixes channels to mono and resamples to 16 kHz. It accepts up to 30 seconds per file and generates up to 192 tokens. Split longer or unusually dense recordings into shorter clips.

- **No CUDA GPU?** Add `--device cpu` to either command. CPU uses float32 and needs more memory and time.
- **Trying another rank?** Run `python transcribe_skyrim.py sample.wav --rank 64`. Choices are 64, 96, 128, 192 and 256. The default is 256 because it had the lowest raw word error rate in the [rank comparison](docs/2026-12-15-public-data-rank-sweep.md).
- **Already downloaded the files?** Use `--base ./cohere-base --adapters ./skyrimnet`. The adapter folder must contain `adapter-manifest.json` and, for the default rank, `rank-256/run-config.json` and `rank-256/adapter-step-01486.safetensors`.
- **Checksum error?** Check that the manifest and both files came from the same release. Replace the mismatched files before retrying.

This command uses greedy decoding without name hints. The four-beam calibration settings apply to a different decoder. The MLX server's `--adapter` flag expects older merged weights. For live requests on Apple Silicon, follow the server guide below.

Tested on Windows with Python 3.12, PyTorch 2.14.1 (CUDA 13.0) and Transformers 5.27.1.

## Quick start for the Apple Silicon server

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

### How close did the public adapters get to the private checkpoints?

I wanted to see whether I could match the earlier Skyrim-trained checkpoints while keeping private Skyrim audio out of training. V6 and V7 learned from original game recordings. For the [five public adapters](https://huggingface.co/rhinos0608/cohere-transcribe-2b-skyrimnet-adapters), I started again from the original Cohere 2B model. I used public English speech and 5,727 synthetic clips made from SkyrimNet play-session text with VCTK reference voices. I excluded the earlier synthetic clips based on game voices and reserved original game audio for evaluation.

**Rank 256 came closest in raw transcription.** On the same 2,559 English recordings, it made about four more word errors per 1,000 reference words than V7. The bigger gap was in names. Rank 256 caught about 79 out of every 100 spoken names, compared with 86 for V7.

| Checkpoint | Raw word error rate ↓ | Name recall ↑ |
| --- | ---: | ---: |
| Original Cohere 2B | 4.409% | 72.07% |
| Public rank 64 | 3.99% | 76.56% |
| Public rank 96 | 4.39% | 76.27% |
| Public rank 128 | 4.66% | 77.06% |
| Public rank 192 | 4.08% | 78.80% |
| **Public rank 256** | **3.799%** | **79.38%** |
| Private V6 | 3.349% | 86.25% |
| Private V7 epoch 2 (selected) | 3.370% | 85.89% |

All rows use raw decoding without name hints. Rank 256 closed about 59% of the gap in word error rate between the original model and V7. It still trailed V7 by 0.429 percentage points in word error rate and 6.51 points in name recall. V6 had the lowest word error rate, but V7 caught more custom names (63.64% versus 60.74%) and remains the private deployment choice.

The public release offers a way to improve on the base model without training on original game recordings. It fell short of V7 on both measures. The training mix and adapter rank also changed, so we can't attribute the whole gap to removing game audio.

[Full rank sweep and decoding settings](https://github.com/rhinos0608/cohere-context-2b/blob/main/docs/2026-12-15-public-data-rank-sweep.md) · [Release data and licensing audit](https://huggingface.co/rhinos0608/cohere-transcribe-2b-skyrimnet-adapters/blob/main/LICENSING-AUDIT.md)

### What the fresh evaluation contains

This matters when interpreting the Scribe comparison: **the 2,559-clip primary subset contains 1,408 original Skyrim/DLC recordings, 751 original voiced-mod recordings, and 400 clean LibriSpeech recordings. No Reverb-generated speech is included in that primary result.** All checkpoint and Scribe comparisons below use these same files.

| Evaluation source | Clips | Voice/speaker coverage |
| --- | ---: | --- |
| Original Skyrim/DLC, voice types used in local training | 650 | 79 voice-type labels |
| Original Skyrim/DLC, voice types held out from local training | 749 | 12 voice-type labels |
| Original Skyrim/DLC, rare-term examples | 9 | 5 previously trained voice-type labels |
| Originally recorded mod dialogue | 560 | 8 mod voice labels |
| Originally recorded mod dialogue with custom names | 191 | 6 labels, overlapping the 8 mod labels above |
| LibriSpeech clean human speech | 400 | **10 distinct reader IDs not present in local training or validation** |
| **Fresh total** | **2,559** | **1,219 term-positive and 1,340 term-negative clips** |

**"Unseen voice" is not the same as an unseen human speaker.** The 749 Skyrim clips use 12 *game voice-type labels* absent from the original Skyrim fine-tuning set, but **all 12 were represented in the earlier held-out validation material**. One performer may voice multiple game types; human-actor separation cannot be established from voice folders alone. The modded voices are distinct labels, but several corresponding characters were also used as cloned Reverb training voices, so those 751 clips are **not certified speaker-disjoint**. The 400 LibriSpeech clips have the clearest verifiable separation: 10 reader IDs absent from both 1,200 LibriSpeech training clips and the 96 LibriSpeech validation clips. Even there, overlap with the public base model's original pretraining is unknown.

The complete **4,417-clip** suite separately contains 1,234 earlier validation clips (318 original Skyrim, **820 Reverb-synthesized SkyrimNet conversation clips**, 96 LibriSpeech), 384 generated matched-name/control diagnostics, and 240 noise/echo stress clips. Those were **not pooled into the fresh natural-speech score**. See [source counts and speaker audit](docs/benchmark-composition.md).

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

### Contextual hints on the same 2,559 recordings

We also ran each 2B checkpoint with the **same four-beam CUDA decoder**, once without hints and once with an **identical fixed roster of 96 game-related names, places and terms**, including on recordings containing *none* of those names. Unlike the raw greedy table above, these results measure the **effect of hinting** with that particular decoder. All rows use the same frozen audio, reference text, hint list and scoring.

| 2B checkpoint | No-hint WER | 96-hint WER | Name recall, no hint → hint | Extra named-term occurrences with hints |
| --- | ---: | ---: | ---: | ---: |
| Original 2B | 4.371% | **4.028%** | 72.87% → 81.55% | 14 |
| V6 | **3.285%** | 6.170% | 86.69% → 91.61% | 30 |
| **V7 epoch 2** | 3.298% | **4.931%** | 86.83% → 91.39% | **36** |
| V8 uniform | 3.261% | 6.050% | 87.70% → 91.90% | 43 |
| V8 original-speech weighted | 3.325% | 5.187% | 87.34% → 91.68% | 41 |
| V8 narrower attention | 3.298% | 5.821% | 87.12% → 91.53% | 42 |
| V8 general → domain | 3.306% | 6.521% | 87.63% → 91.90% | 43 |

The original 2B benefited from the hints on this test. But **V6–V8 generally gained some name recall while losing considerable overall transcription accuracy**. Extra-term counts include spelling and inflection mismatches; they are not exclusively invented characters. This aggressive fixed 96-term CUDA decoder was **not** the adaptive MLX decoder selected for production.

### Contextual bias calibration and benchmark limitations

The contextual reward is an additive decoder log-score adjustment, not a probability or a training hyperparameter. Higher rewards can recover rare names but can also promote acoustically incorrect hinted words, increasing substitutions, insertions, repetition and overall word error rate (WER). Fine-tuned checkpoints may need less contextual pressure than stock checkpoints because some domain vocabulary is already encoded in the weights. The optimum is checkpoint-, decoder- and hint-roster-dependent.

The MLX implementation exposes the following settings (see [presets.py](cohere_context/presets.py) and [decoder.py](cohere_context/decoder.py)):

| Parameter | Current setting / meaning |
| --- | --- |
| `COHERE_CONTEXT_BIAS` | Base reward: balanced/precision +8; recall/precision-high +16; legacy +16; stock disables hints |
| `COHERE_CONTEXT_START_GAP` | 9 by default; maximum score gap for starting a hinted term |
| `COHERE_CONTEXT_BEAMS` | 4 by default, bounded to 2–8 |
| `COHERE_CONTEXT_PROFILE` | Auto, focused, crowded or legacy; changes the reward shaping |
| Adaptive preset | Frequency-dependent base reward from +12 for unseen terms down to +5 for terms with at least 32 training occurrences; logarithmic interpolation; requires real training counts |

These are base rewards, not identical effective bonuses for every spelling: token length, roster size, profile and prefix shaping can modify the reward. Precision presets additionally verify contextual edits against an unhinted hypothesis. The adaptive preset uses its fixed frequency-dependent rule rather than an arbitrary bias override.

**Completed calibration (15 December 2026):** the five public-data rank candidates were tested at strengths 0 and +2 through +12 on a frozen 100-clip panel. R64/R96 selected +5; R128/R192/R256 selected +2. All five selected settings were re-evaluated on the full 2,559-clip fresh subset. Relative to fixed +8, calibrated WER and false name insertions fell for every candidate, with some recall loss. Rank 192 achieved 4.108% calibrated WER; rank 96 achieved 84.15% name recall and 83.88% custom-name recall. See [the full report](docs/2026-12-15-public-data-rank-sweep.md#checkpoint-specific-contextual-bias-calibration). Other decoder dimensions were not jointly optimized; +1 was not tested.

**Interpretation of the published CUDA contextual table:** the 2,559-clip four-beam comparison used fixed `strength=8`, `prefix_fraction=0.5`, and the same 96 terms for every clip, including negatives. This is a prefix-potential shallow-fusion decoder, not the MLX adaptive implementation described above. The fixed +8 is potentially too aggressive for adapted checkpoints: V6–V8 gained name recall while overall WER generally worsened. This observation establishes a trade-off at that operating point, not that the model weights or contextual method necessarily degrade accuracy at all strengths. The raw and matched no-hint tables are unaffected. Earlier exploratory calibration does not establish the optimum for the current checkpoint set; the completed validation-first matrix above evaluates the new public-data rank sweep, not the historical V6-V8 checkpoints.

### Scribe V3's contextual effect, broken down by source

The ElevenLabs **Scribe V3** API was evaluated on **exactly the same 2,559 recordings and the same fixed 96-term roster**, both without and with keyterms. Its aggregate WER fell from **3.620% to 2.848%** and name recall rose from **81.04% to 95.44%**; custom-name recall reached **93.39%** with keyterms. There were **21 flagged extra-name occurrences**, versus 11 without keyterms.

| Matched Scribe V3 subgroup | Clips | No-hint WER | 96-keyterm WER | Name recall: no hints → keyterms |
| --- | ---: | ---: | ---: | ---: |
| Skyrim/DLC, 79 trained voice types | 650 | 2.310% | **1.929%** | 94.03% → 98.29% |
| Skyrim/DLC, 12 held-out voice types | 749 | 3.703% | **2.997%** | 81.65% → 90.21% |
| Originally voiced mod dialogue | 560 | 4.867% | **4.041%** | 81.30% → 96.48% |
| Mod dialogue with custom names | 191 | 7.713% | **3.381%** | 50.48% → 95.19% |
| LibriSpeech, 10 held-out readers | 400 | **2.134%** | 2.209% | No target names |
| Skyrim/DLC rare terms | 9 | 1.887% | 0.000% | 77.78% → 100%; too few clips to generalize |
| **All 2,559 fresh clips** | **2,559** | 3.620% | **2.848%** | 81.04% → 95.44% |

This is **strong evidence of contextual vocabulary benefit on original and modded Skyrim speech**, including held-out *game voice categories*. It is **not evidence of improved ordinary unseen-speaker ASR**: the 400 independently identified LibriSpeech readers show a small WER regression with hints, and V7 without hints scored **1.716% WER** on those same 400 clips. Scribe also used a different API decoding algorithm from the local CUDA four-beam implementation, so comparing the two evaluates complete systems, not just the base model. Dataset and term list were matched; the public base models' pretraining overlap cannot be audited.

### The decoder on the actual Mac checkpoint

The production decoder was tested separately on **364 paired recordings**, all transcribed with the *same V7 8-bit MLX weights* and a fixed 96-term hint list. Of those, 308 were a deterministic verification sample, 44 were chosen for earlier disagreements, and 12 had caused repetition problems in a different CUDA decoder.

| V7 on the same 364 clips | WER | Expected terms recovered | Clips with extra listed terms | Median time |
| --- | ---: | ---: | ---: | ---: |
| Stock (no hints) | 3.551% | 109/138 | **3** | 238 ms |
| **Adaptive (selected)** | **3.220%** | **134/138** | 14 | 286 ms |

Adaptive recovered 25 more target terms and reduced overall edits on this particular set, but it also produced 11 more clips with extra listed terms. On the 308-clip random sample alone, stock slightly outperformed adaptive on WER (2.431% versus 2.513%); the benefit in the full 364 clips comes largely from the deliberately difficult, name-heavy cases. These scores should not be substituted into the **2,559-clip checkpoint table** above: the audio, hardware and decoding method differ.

Earlier 356-clip MLX preset experiments and CUDA four-beam tests are documented in the [full benchmark and production report](docs/benchmark-2026-12-13.md), rather than being combined into a single leaderboard. Neither a repetition safeguard nor an always-two-pass selector provided a worthwhile accuracy/latency trade-off on the Mac, so neither was deployed.

## Training recipes across generations

The versions are **experiments, not successive uninterrupted epochs**. In particular, **V6 continued from the original 2B V1 epoch-2 adapter, whereas V7 started again from the unadapted 2B base**. That distinction is essential when interpreting the benchmarks above.

| Generation | Starting checkpoint and data | Trainable adaptation | Schedule and outcome |
| --- | --- | --- | --- |
| **Nano V1** | Original Nano; **7,370** Skyrim/LibriSpeech clips | **Rank 16, α32**, 24 decoder attention projections, layers 1–3 | **1e-4**, effective batch **16**, 2 epochs attempted; **epoch 1 selected**, epoch 2 rejected for severe general-speech regression |
| **2B V1** | Original 2B; same **7,370** clips | **Rank 16, α32**, 24 attention projections, layers 5–7 | **1e-4**, batch **16**, 2 epochs / **922 steps**; **epoch 2 selected** |
| **2B V2/V3** | V1 epoch 2; small experimental synthetic name-focused datasets (**7,707** / **8,218** train rows) | Same rank-16, 24-projection scope | **3e-5**, batch **16**; exploratory runs **stopped without a promoted checkpoint** |
| **V4/V5-era corpus work** | Replaced inadequate generated voice experiments with Reverb-cloned readings of actual **SkyrimNet live-play conversation logs** | Corpus collection, cleaned tagged audio–transcript pairs, review and holdout checks | **Data preparation**, not a separate final benchmarked V4/V5 model |
| **2B V6** | **V1 epoch-2 warm start**; **13,181** clips (6,170 original Skyrim + 5,811 Reverb-voiced SkyrimNet lines + 1,200 LibriSpeech) | Rank **16**, α32, 24 projections | **3e-5**, batch **16**, one epoch / **824 steps**; selected V6 checkpoint |
| **2B V7 (selected)** | **Fresh original 2B base**, same 13,181 clips | Rank **32**, α64, **55 modules**, including attention and MLP projections in decoder layers 3–7 | **3e-5**, effective batch **24**, **2 epochs / 1,100 steps**. Epoch 1: uniform sampling; epoch 2: capped rare-name/hard-example replay. **Epoch 2 selected** |
| **2B V8, four branches** | Each **continues from V7 step 1,100**, same corpus | Rank 32, α64 retained; one branch updates only final-layer attention | **1e-5**, batch **24**, **550 steps per branch**; varied uniform/62:28:10 mixtures, narrow adaptation, or general→domain order. **None promoted** |

The early LoRA recipes used AdamW, short warm-up followed by cosine learning-rate decay, gradient clipping and mild gain/noise augmentation. V7 also changed the **training calculation**: gradients were accumulated with token-count weighting rather than simply averaging microbatch losses, avoiding short-versus-long transcript weighting errors. The expanded V7 modules and rare/hard replay targeted persistent unusual-name errors while LibriSpeech replay and retention tests protected general English.

For V7's **second epoch**, name-bearing rows used approximately **70% uniform / 20% rarity-weighted / 10% mined hard-example** draws; non-name rows used **90% uniform / 10% hard** draws, with repeated samples capped at **three**. V8's four controlled branches all had the same starting V7 weights and training budget: one kept the uniform mixture, one tried **62% original Skyrim / 28% Reverb / 10% LibriSpeech**, one limited trainable modules, and the fourth trained **1,200 LibriSpeech examples first, then 11,981 domain examples** without resetting its optimizer or LR schedule.

Read [full recipe history, stop/selection criteria and exact per-run configuration](docs/training-recipes.md). The **matched 2,559-clip checkpoint scores** above remain the comparison; small internal validation numbers from different run generations are not inserted into that leaderboard.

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
