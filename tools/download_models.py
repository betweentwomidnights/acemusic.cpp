"""Download the ACE Music GGUF bundle from Hugging Face. ACE Music https://acemusic.ai"""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile

from model_artifacts import DEFAULT_NAMESPACE, MANIFEST_SHA256, REVISION, STAGES, build_download_plan


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
        return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    p.add_argument("--stage", action="append", choices=STAGES, help="repeat to select components")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--replace", action="store_true", help="replace local files with different checksums")
    args = p.parse_args()
    repo, names = build_download_plan(args.namespace, args.stage)
    print(f"{repo}@{REVISION}")
    print("Review the license before use at https://huggingface.co/"+repo+"/blob/main/LICENSE")
    if args.dry_run:
        print("\n".join(names))
        return
    from huggingface_hub import hf_hub_download

    root = args.models_dir
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as staging:
        def fetch(name):
            return Path(hf_hub_download(repo, name, revision=REVISION, local_dir=staging))

        manifest = fetch("SHA256SUMS")
        if digest(manifest) != MANIFEST_SHA256:
            raise RuntimeError("unexpected manifest digest")
        expected = {name: sha for sha, name in (line.split("  ", 1) for line in manifest.read_text().splitlines())}
        for name in names:
            dest = root/name
            if dest.exists():
                if digest(dest) == expected[name]:
                    print("Verified", name)
                    continue
                if not args.replace:
                    raise FileExistsError(f"{dest} differs from this release. Use --models-dir or --replace.")
            src = fetch(name)
            if digest(src) != expected[name]:
                raise RuntimeError(f"checksum mismatch for {name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            src.replace(dest)
            print("Installed", dest)
        shutil.copyfile(manifest, root/"SHA256SUMS")


if __name__ == "__main__":
    main()
