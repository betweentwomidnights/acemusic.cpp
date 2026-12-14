"""Compare selected GPU/CPU matrix products to the original weight bundles."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from safetensors import safe_open


def check(stage, name, matrix):
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "projection.bin"
        subprocess.run([sys.argv[1], f"models/{stage}.gguf", name, target], check=True)
        actual = np.fromfile(target, np.float32)
    expected = matrix @ ((np.arange(matrix.shape[1]) % 17 - 8) / 8)
    error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    print(name, "relative error", error, flush=True)
    assert error < 0.02


with safe_open("models/lm-int8/model.safetensors", "pt") as f:
    key = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    packed = f.get_tensor(key + "_packed").numpy().astype(np.int64)
    codes = ((packed[:, :, None] >> np.arange(0, 32, 8)) & 255) - 128
    scales = f.get_tensor(key + "_scale").float().numpy()
    matrix = codes.reshape(len(scales), -1) * scales.repeat(32, axis=1)
    check("lm-int8", key.replace("model.language_model", "lm"), matrix)

with safe_open("models/dit/weights.safetensors", "pt") as f:
    key = "model.flow_head.weight"
    check("dit", key, f.get_tensor(key).float().numpy())
