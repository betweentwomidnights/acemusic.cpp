"""Run the released noise and ODE recipe around an independent FP32 flow graph."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from safetensors import safe_open
import torch
from torch.nn import functional as F

from transformer_parity import attention, delta, rms

sys.path.insert(0, str(Path("refs/upstream/acemusic/backend/pytorch").resolve()))
from dit_noise import seeded_noise
from dit_sampling import flow_sample


def predict(source, text, music, value, time):
    def read(name):
        return source.get_tensor("model." + name).float()

    def affine(x, name):
        return F.linear(x, read(name+".weight"), read(name+".bias"))

    length = len(value)
    silence = source.get_tensor("silence_latents")[0, :length].float()
    pos = torch.arange(length)
    marks = torch.where(pos % 5 == 0, pos//5 + 1, 0)
    mask = read("embeddings.mask_embed.weight")[1].expand(length, -1)
    patch = torch.cat([affine(value, "target_proj"), affine(silence, "src_proj"), mask,
                       read("embeddings.time_embed.weight")[marks]], -1)
    audio = F.conv1d(patch.T, read("proj_in.weight"), read("proj_in.bias")).T + music
    phase = time * 10000**(-torch.arange(128).float()/128)
    t = affine(F.silu(affine(torch.cat([phase.cos(), phase.sin()]), "t_embed.mlp.0")), "t_embed.mlp.2")
    h = torch.cat([text, read("vocal_ref_encoder.null_token")[0], t[None], audio])
    for i in range(24):
        p = f"transformer.layers.{i}."
        x = rms(h, read(p+"input_layernorm.weight"))
        queries = []
        if i % 4 == 3:
            y = attention(x, lambda key: read(p+"self_attn."+key), causal=False, queries=queries)
        else:
            y = delta(x.flip(0) if i%2 else x, lambda key: read(p+"linear_attn."+key), queries=queries)
            if i%2:
                y = y.flip(0)
                queries[0] = queries[0].flip(0)
        if i >= 18:
            q = queries[0][-length:]
            def memory(name):
                return read(p+name).reshape(16, *q.shape[1:]).transpose(0, 1)
            update = F.scaled_dot_product_attention(q.transpose(0, 1), memory("refiner_key"), memory("refiner_value"))
            y[-length:] += read(p+"refiner_scale") * update.transpose(0, 1).flatten(1)
        h += y
        z = rms(h, read(p+"post_attention_layernorm.weight"))
        h += F.linear(F.silu(F.linear(z, read(p+"mlp.gate_proj.weight"))) *
                      F.linear(z, read(p+"mlp.up_proj.weight")), read(p+"mlp.down_proj.weight"))
    audio = rms(h[-length:], read("final_norm.weight"))
    return affine(F.conv_transpose1d(audio.T, read("proj_out.weight"), read("proj_out.bias")).T, "flow_head")


with torch.no_grad(), tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    torch.manual_seed(67)
    prompt, lyric, music = [torch.randn(count, 2048)*0.1 for count in (3, 2, 8)]
    for name, rows in (("prompt", prompt), ("lyric", lyric), ("music", music)):
        rows.numpy().tofile(tmp/(name+".f32"))
    seed = 37
    text = torch.cat([prompt, lyric])
    noise = seeded_noise(768, seed)[:len(music)]
    for solver, steps in (("euler", 1), ("ab3", 3)):
        subprocess.run([sys.argv[1], "models/dit.gguf", tmp, tmp/"output", str(seed), str(steps), solver], check=True)
        native = np.fromfile(tmp/"output", "<f4").reshape(noise.shape)
        with safe_open("models/dit/weights.safetensors", "pt") as weights:
            def velocity(x0, eps, t):
                return predict(weights, text, music, (1-t)*x0+t*eps, t)
            reference = flow_sample(solver, velocity, noise, steps+int(solver=="ab3"), 1.).numpy()
        error = np.linalg.norm(native-reference)/np.linalg.norm(reference)
        print(solver, "relative latent error", error, flush=True)
        assert error < .04

    prefix = np.full((3, 128), 0.125, dtype="<f4")
    prefix.tofile(tmp/"prefix")
    subprocess.run([sys.argv[1], "models/dit.gguf", tmp, tmp/"output",
                    str(seed), "1", "euler", tmp/"prefix"], check=True)
    native = np.fromfile(tmp/"output", "<f4").reshape(noise.shape)
    assert np.array_equal(native[:len(prefix)], prefix)
    assert np.isfinite(native).all()
