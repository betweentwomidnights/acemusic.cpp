"""Cross-check native Flash visits and both DiT encoders against FP32 PyTorch.

Reads the original safetensors one layer at a time without importing upstream
runtime dependencies. Runs a full prefill and a split prefill on the same ids.
"""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn import functional as F

torch.set_num_threads(4)


def rms(x, w):
    return F.rms_norm(x, (x.shape[-1],), 1 + w, 1e-6)


def attention(x, w, *, causal=True, queries=None):
    length = len(x)

    def rotate(x):
        freq = 1e7 ** (-torch.arange(32).float() / 32)
        theta = torch.arange(length)[:, None, None] * freq
        a, b = x[..., :64].chunk(2, -1)
        return torch.cat((a*theta.cos()-b*theta.sin(), b*theta.cos()+a*theta.sin(), x[..., 64:]), -1)

    q, gate = F.linear(x, w("q_proj.weight")).reshape(length, 8, 512).chunk(2, -1)
    k = F.linear(x, w("k_proj.weight")).reshape(length, 2, 256)
    v = F.linear(x, w("v_proj.weight")).reshape(length, 2, 256)
    q = rotate(rms(q, w("q_norm.weight")))
    k = rotate(rms(k, w("k_norm.weight")))
    if queries is not None:
        queries.append(q)
    y = F.scaled_dot_product_attention(q.transpose(0, 1), k.repeat_interleave(4, 1).transpose(0, 1),
                                       v.repeat_interleave(4, 1).transpose(0, 1), is_causal=causal)
    return F.linear((y.transpose(0, 1)*gate.sigmoid()).flatten(1), w("o_proj.weight"))


def delta(x, w, *, queries=None):
    mixed = F.linear(x, w("in_proj_qkv.weight"))
    mixed = F.conv1d(F.pad(mixed.T, (3, 0)), w("conv1d.weight"), groups=6144).T
    q, k, v = F.silu(mixed).reshape(len(x), 3, 16, 128).unbind(1)
    if queries is not None:
        queries.append(q)
    q = q / (q.square().sum(-1, True) + 1e-6).sqrt() / 128**0.5
    k = k / (k.square().sum(-1, True) + 1e-6).sqrt()
    a = F.linear(x, w("in_proj_a.weight")) + w("dt_bias")
    decay = (-w("A_log").exp()*F.softplus(a)).exp()
    beta = F.linear(x, w("in_proj_b.weight")).sigmoid()
    state = torch.zeros(16, 128, 128)
    result = []
    for i in range(len(x)):
        state *= decay[i, :, None, None]
        correction = (v[i] - (state*k[i, :, :, None]).sum(1)) * beta[i, :, None]
        state += k[i, :, :, None] * correction[:, None, :]
        result.append((state*q[i, :, :, None]).sum(1))
    y = F.rms_norm(torch.stack(result), (128,), w("norm.weight"), 1e-6)
    return F.linear(y.flatten(1)*F.silu(F.linear(x, w("in_proj_z.weight"))), w("out_proj.weight"))


def reference(source, prefix, ids, noise=None):
    keys = set(source.keys())

    def read(key):
        if key in keys:
            return source.get_tensor(key).float()
        packed = source.get_tensor(key+"_packed")
        scale = source.get_tensor(key+"_scale").float()
        return ((packed.view(torch.uint8).float()-128).reshape(*scale.shape, 32)*scale[..., None]).flatten(1)

    embed = source.get_tensor(prefix.replace("transformer.", "")+"embed_tokens.weight")
    h = embed[ids].float()
    layout = list(range(24))
    if noise is not None:
        loop = load_file("models/lm-int8/loop/weights.safetensors")
        step = F.softplus(loop["dt_bias"].float())
        decay = (-step*loop["log_a"].float().exp()).exp()
        layout[16:16] = range(8, 16)
    for visit, index in enumerate(layout):
        if noise is not None and visit in (8, 16):
            if visit == 8:
                write = F.linear(h, loop["projection.weight"].float())*step
                h = noise
            h = h*decay
            coeff = (h*write).sum(-1, True)/(write.square().sum(-1, True)+1e-6)
            h = h - coeff*write + write
        base = f"{prefix}layers.{index}."
        z = rms(h, read(base+"input_layernorm.weight"))
        if index % 4 == 3:
            h += attention(z, lambda key: read(base+"self_attn."+key))
        else:
            h += delta(z, lambda key: read(base+"linear_attn."+key))
        z = rms(h, read(base+"post_attention_layernorm.weight"))
        up = F.linear(z, read(base+"mlp.up_proj.weight"))
        gate = F.silu(F.linear(z, read(base+"mlp.gate_proj.weight")))
        h += F.linear(gate*up, read(base+"mlp.down_proj.weight"))
    if noise is not None:
        last = rms(h[-1], read(prefix+"norm.weight"))
        return F.linear(last, torch.cat([embed[248077:], embed[[248044, 248046]]]).float())
    h = rms(h, read(prefix.replace("transformer.", "")+"norm.weight"))
    p = "model.prompt_proj" if prefix.startswith("prompt") else "model.lyric_proj"
    return F.linear(h, read(p+".weight"), read(p+".bias"))


def check(path, expected, tolerance):
    native = np.fromfile(path, "<f4").reshape(expected.shape)
    error = np.linalg.norm(native-expected.numpy()) / np.linalg.norm(expected.numpy())
    print(path.name, "relative error", error, flush=True)
    assert error < tolerance


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder, torch.no_grad():
        tmp = Path(folder)
        ids = [248045, 8948, 198, 2]
        noise = torch.randn(len(ids), 2048, generator=torch.Generator().manual_seed(42))/2048**0.5
        with (tmp/"request").open("wb") as f:
            np.array([len(ids), *ids], "<i4").tofile(f)
            noise.numpy().tofile(f)
        for batch in (1, 2, len(ids)):
            subprocess.run([sys.argv[1], "models/lm-int8.gguf", tmp/"request", tmp/f"logits-{batch}",
                            "music", "0", "42", str(batch), "0"], check=True)
        with safe_open("models/lm-int8/model.safetensors", "pt") as source:
            expected = reference(source, "model.language_model.", ids, noise)
        for batch in (1, 2, len(ids)):
            check(tmp/f"logits-{batch}", expected, .055)

        np.asarray(ids, "<i4").tofile(tmp/"text")
        # A tagged English verse that can overflow the CUDA lyric tower.
        lyric_ids = [2, 53115, 198, 268, 271, 2, 15482, 2147, 198, 58, 65746, 60, 198,
                     40, 5106, 279, 3136, 1724, 198, 2939, 3609, 279, 6353, 16821, 248044, 198]
        np.asarray(lyric_ids, "<i4").tofile(tmp/"lyric-input")
        codes = [0, 1, 1777, 32767]
        np.asarray(codes, "<i4").tofile(tmp/"codes")
        subprocess.run([sys.argv[2], "models/dit.gguf", tmp/"text", tmp/"lyric-input",
                        tmp/"prompt", tmp/"lyrics", tmp/"codes", tmp/"music"], check=True)
        with safe_open("models/dit/weights.safetensors", "pt") as source:
            rows = source.get_tensor("model.embeddings.ace_music_token_embed.weight")[codes].float()
            proj = source.get_tensor("model.embeddings.ace_music_token_proj.weight").float()
            check(tmp/"music", F.linear(rows, proj), .005)
            check(tmp/"prompt", reference(source, "prompt_encoder.transformer.", ids), .025)
            check(tmp/"lyrics", reference(source, "lyrics_encoder.transformer.", lyric_ids), .025)
