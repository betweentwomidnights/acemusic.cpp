"""Published Flash bundle. Keep the revision and manifest digest together."""
DEFAULT_NAMESPACE = "thepatch"
REPO = "ACE-Music-V1-Flash-GGUF"
REVISION = "65bc2dedd29d98cb30d7158778360ad40d2d3f55"
MANIFEST_SHA256 = "e4b839b71cd8f5b78bfc80f80f0e3bf682be0b9809c52ded3c5de2c96c4c1678"
STAGES = {
    "lm": ("lm-int8.gguf", "lm-int8/tokenizer.json"),
    "dit": ("dit.gguf", "dit/tokenizer/tokenizer.json"),
    "decoder": ("decoder.gguf",),
}


def build_download_plan(namespace=DEFAULT_NAMESPACE, stages=()):
    names = ["LICENSE", "LICENSE-APACHE-2.0.txt", "NOTICE"]
    for stage in dict.fromkeys(stages or STAGES):
        names.extend(STAGES[stage])
    return f"{namespace}/{REPO}", names
