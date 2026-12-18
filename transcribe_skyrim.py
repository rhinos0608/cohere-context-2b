"""Transcribe one English clip with the SkyrimNet public rank-sweep adapters."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from scipy.signal import resample_poly
from torch import nn
from torch.nn.functional import linear
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

BASE = "CohereLabs/cohere-transcribe-2.0"
REPO = "rhinos0608/cohere-transcribe-2b-skyrimnet-adapters"
WEIGHTS = "adapter-step-01486.safetensors"
RANKS = (64, 96, 128, 192, 256)


class AdaptedLinear(nn.Module):
    def __init__(self, base, a, b, scale):
        super().__init__()
        self.base = base
        self.register_buffer("a", a.to(base.weight.device, torch.float32))
        self.register_buffer("b", b.to(base.weight.device, torch.float32))
        self.scale = scale

    def forward(self, x):
        change = linear(linear(x.float(), self.a), self.b)
        return self.base(x) + change.to(x.dtype) * self.scale


def load_rank(root, rank):
    if root is None:
        root = Path(snapshot_download(
            REPO, allow_patterns=["adapter-manifest.json", f"rank-{rank}/*"]
        ))
    folder = root / f"rank-{rank}"
    manifest = json.loads((root / "adapter-manifest.json").read_bytes())
    for name in (WEIGHTS, "run-config.json"):
        with (folder / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != manifest["ranks"][str(rank)][name]["sha256"]:
            raise ValueError(f"Checksum mismatch for {folder / name}")
    config = json.loads((folder / "run-config.json").read_bytes())
    if config["rank"] != rank or config["alpha"] != 2 * rank:
        raise ValueError("Unexpected adapter rank or scaling")
    return config, load_file(str(folder / WEIGHTS))


def attach(model, config, tensors):
    rank = config["rank"]
    names = config["modules"]
    expected = {f"{n}.lora_{side}.weight" for n in names for side in "AB"}
    if len(names) != 88 or len(expected) != 176 or tensors.keys() != expected:
        raise ValueError("Expected exactly 88 pairs of decoder adapter tensors")
    layers = []
    for name in names:
        layer = model.get_submodule(name)
        a, b = (tensors[f"{name}.lora_{s}.weight"] for s in "AB")
        if a.shape != (rank, layer.in_features) or b.shape != (layer.out_features, rank):
            raise ValueError(f"Adapter shape mismatch at {name}")
        layers.append((name, layer, a, b))
    for name, layer, a, b in layers:
        model.set_submodule(name, AdaptedLinear(layer, a, b, config["alpha"] / rank))


def read_audio(path):
    info = sf.info(path)
    if not 0 < info.duration <= 30:
        raise ValueError("Use a nonempty clip up to 30 seconds. Split longer files first.")
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = samples.mean(axis=1)
    if rate != 16000:
        divisor = math.gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // divisor, rate // divisor)
    return audio


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="short WAV or FLAC file")
    parser.add_argument("--rank", type=int, choices=RANKS, default=256)
    parser.add_argument("--base", default=BASE, help="base model ID or local directory")
    parser.add_argument("--adapters", type=Path, help="local folder containing the manifest and rank directories")
    parser.add_argument("--base-only", action="store_true", help="skip the adapter for comparison")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Install CUDA PyTorch or pass --device cpu.")
    dtype = torch.float32
    if args.device == "cuda" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    audio = read_audio(args.audio)
    if not args.base_only:
        config, tensors = load_rank(args.adapters, args.rank)
    proc = AutoProcessor.from_pretrained(args.base)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.base, dtype=dtype, attn_implementation="sdpa", use_kernels=False
    ).to(args.device)
    if not args.base_only:
        attach(model, config, tensors)
    model.eval()
    request = proc.apply_transcription_request(audio, language="en", transcript_mode="clean")
    inputs = {
        key: value.to(args.device, dtype if value.is_floating_point() else value.dtype)
        for key, value in request.items() if torch.is_tensor(value)
    }
    output = model.generate(
        **inputs, max_new_tokens=192, do_sample=False, num_beams=1, use_cache=True
    )
    text = proc.decode(output, skip_special_tokens=True)
    print(text if isinstance(text, str) else text[0])


if __name__ == "__main__":
    main()
