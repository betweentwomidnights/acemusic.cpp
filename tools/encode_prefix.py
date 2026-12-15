"""Run separately installed community encoders with the same local WAV."""
import subprocess


def encode_prefix(args):
    directory = args.encoder_dir.resolve()
    opening = args.audio_from.resolve(strict=True)
    token_script = directory / "flash_reference.py"
    token_weights = directory / "flash-audiotok-v1.safetensors"
    latent_script = directory / "flash_encode.py"
    latent_weights = directory / "flash-latent-translator-v1.safetensors"
    for path in (token_script, token_weights, latent_script, latent_weights):
        if not path.is_file():
            raise FileNotFoundError(path)
    token_output = (args.out / "encoded-audio").resolve()
    latent_output = (args.out / "encoded-latents.npy").resolve()
    # Keep a virtual environment's interpreter link. Resolving it starts the base
    # interpreter without the environment's packages.
    python = args.encoder_python.absolute()
    if not python.is_file():
        raise FileNotFoundError(python)
    # CPU encoding keeps the application GPU available for the native stages.
    subprocess.run([python, token_script, opening, "--checkpoint", token_weights,
                    "--part", "whole", "--device", "cpu", "--out", token_output],
                   check=True)
    subprocess.run([python, latent_script, opening, "--weights", latent_weights,
                    "--device", "cpu", "--gain-db", "-3", "--out", latent_output],
                   check=True)
    return token_output.with_suffix(".npy"), latent_output
