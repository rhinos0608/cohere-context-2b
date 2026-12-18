"""Offline tests for the optional PyTorch CLI. Run python test_transcribe_skyrim.py."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn

from transcribe_skyrim import attach, read_audio


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.ModuleList(nn.Linear(2, 3, bias=False) for _ in range(88))
        names = [str(i) for i in range(88)]
        self.config = dict(modules=names, rank=64, alpha=128)
        self.data = {}
        for name in names:
            self.data[f"{name}.lora_A.weight"] = torch.ones(64, 2)
            self.data[f"{name}.lora_B.weight"] = torch.ones(3, 64)

    def test_scaled_update(self):
        x = torch.ones(1, 2)
        original = self.model[0](x)
        attach(self.model, self.config, self.data)
        torch.testing.assert_close(self.model[0](x), original + 256)

    def test_shape_failure_leaves_model_unchanged(self):
        self.data["87.lora_B.weight"] = torch.ones(4, 64)
        with self.assertRaises(ValueError):
            attach(self.model, self.config, self.data)
        self.assertIsInstance(self.model[0], nn.Linear)

    def test_missing_tensor(self):
        self.data.pop("0.lora_A.weight")
        with self.assertRaises(ValueError):
            attach(self.model, self.config, self.data)

    def test_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.wav"
            sf.write(path, np.zeros((8000, 2)), 8000)
            self.assertEqual(read_audio(path).shape, (16000,))
            sf.write(path, np.zeros(31 * 8000), 8000)
            with self.assertRaises(ValueError):
                read_audio(path)


if __name__ == "__main__":
    unittest.main()
