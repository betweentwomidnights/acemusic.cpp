"""Convert the three ACE Music V1 Flash inference stages independently."""
import argparse
from pathlib import Path

import gguf
import numpy as np
from safetensors import safe_open


def convert(root, stage):
    directory = root / stage
    target = root / (stage + ".gguf")
    tmp = target.with_suffix(".gguf.tmp")
    writer = gguf.GGUFWriter(tmp, "acemusic", use_temp_file=True)
    writer.add_string("general.description", "Modified by thepatch. Converted from ACE Music v1 Flash to acemusic.cpp GGUF with changed tensor names, layouts and precision. See LICENSE and NOTICE.")
    writer.add_string("acemusic.stage", stage)
    parts = [("", "weights")]
    if stage == "lm-int8":
        parts = [("", "model"), ("loop/", "weights")]
    for prefix, basename in parts:
        folder = directory / prefix
        writer.add_string("acemusic." + prefix.replace("/", ".") + "config",
                          (folder / "config.json").read_text(encoding="utf8"))
        with safe_open(folder / (basename + ".safetensors"), "pt") as f:
            for key in f.keys():
                if key.endswith(("weight_scale", "weight_shape")):
                    continue
                name = prefix.replace("/", ".") + key.replace("model.language_model.", "lm.")
                name = name.replace(".transformer.layers.", ".blk.")
                if len(name.encode()) >= 64:
                    raise ValueError(name)
                x = f.get_tensor(key)
                if key.endswith("weight_packed"):
                    # Flash W8 stores four offset-binary bytes per little-endian word.
                    # Each 32-column group maps directly to one GGML Q8_0 block.
                    base = key.removesuffix("_packed")
                    rows, cols = f.get_tensor(base + "_shape").tolist()
                    scale = f.get_tensor(base + "_scale").float().numpy()
                    assert scale.shape == (rows, cols // 32)
                    blocks = np.empty((rows, cols // 32, 34), np.uint8)
                    blocks[:, :, :2] = scale.astype("<f2").view(np.uint8).reshape(rows, -1, 2)
                    blocks[:, :, 2:] = x.numpy().view(np.uint8).reshape(rows, -1, 32) ^ 128
                    writer.add_tensor(name.removesuffix("_packed"), blocks.reshape(rows, -1),
                                      raw_dtype=gguf.GGMLQuantizationType.Q8_0)
                    continue
                if stage == "decoder" and x.ndim == 4:
                    x = x.permute(0, 3, 1, 2)
                    if "transposed_conv" in key:
                        x = x.flip(2, 3)
                x = x.half() if x.ndim >= 2 and key.endswith("weight") else x.float()
                writer.add_tensor(name, np.atleast_1d(x.contiguous().numpy()))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    tmp.replace(target)
    print(target, target.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(epilog="ACE Music https://acemusic.ai")
    parser.add_argument("root", type=Path)
    parser.add_argument("stages", nargs="*", default=["decoder", "lm-int8", "dit"])
    args = parser.parse_args()
    for stage in args.stages:
        convert(args.root, stage)
