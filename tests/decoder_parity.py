"""Compare a deterministic latent window against Flash's PyTorch decoder."""
import argparse
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

parser = argparse.ArgumentParser()
parser.add_argument("exe")
parser.add_argument("--frames", type=int, default=4)
parser.add_argument("--upstream", type=Path, default=Path("refs/upstream"))
args = parser.parse_args()
sys.path.insert(0, str(args.upstream / "acemusic/backend/pytorch"))
import audio_decoder_model as ref

torch.manual_seed(741)
x = torch.randn(args.frames, 128) * 0.25
with tempfile.TemporaryDirectory() as folder:
    latent = Path(folder) / "input.f32"
    wav = latent.with_suffix(".wav")
    x.numpy().tofile(latent)
    subprocess.run([args.exe, "models/decoder.gguf", latent, wav], check=True)
    with wave.open(str(wav)) as f:
        assert (f.getframerate(), f.getnchannels(), f.getnframes()) == (48000, 2, 1920*args.frames)
        actual = np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(-1, 2) / 32767.

with torch.no_grad():
    with torch.device("meta"):
        network = ref.SpecDecoder(C0=128)
    weights = load_file("models/decoder/weights.safetensors")
    for name, module in list(network.named_modules()):
        if isinstance(module, (ref.SnakeBeta1d, ref.SnakeBeta2d)):
            weights[name+".alpha"] = weights[name+".alpha"].log()
            weights[name+".beta"] = -weights.pop(name+".inverse_beta").log()
        elif hasattr(module, "parametrizations"):
            torch.nn.utils.parametrize.remove_parametrizations(module, "weight")
            key = name + ".weight"
            w = weights[key]
            if w.ndim == 2:
                w = w.reshape(module.weight.shape)
            elif isinstance(module, torch.nn.ConvTranspose2d):
                w = w.permute(3, 0, 1, 2)
            else:
                w = w.permute(0, 3, 1, 2)
            weights[key] = w.contiguous()
    network.load_state_dict(weights, assign=True)
    expected = []
    for side in network(x.T.unsqueeze(0)):
        spec = torch.complex(side[:, 0], side[:, 1]).transpose(1, 2)
        spec = torch.nn.functional.pad(spec, (0, 0, 0, 1))
        expected.append(ref.istft_center_true(spec, 4096, 480, 4096, torch.hann_window(4096),
                                            len(actual))[0].numpy())
    target = np.stack(expected, 1)
    if abs(target).max() > 1:
        target *= .98 / abs(target).max()
    snr = 20*np.log10(np.linalg.norm(target, axis=0)/np.linalg.norm(target-actual, axis=0))
    print("PCM SNR (dB)", snr, "peak", abs(target).max(), abs(actual).max())
    assert np.all(snr > 25)
