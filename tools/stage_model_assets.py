"""Prepare exported model folders for download hosting and print their catalog entries.

    python tools/stage_model_assets.py [--link] OUT_DIR MODEL_FOLDER [MODEL_FOLDER ...]

Every file of a folder (model.json first) is copied to OUT_DIR as
"<folder>.<file>", the asset names gigaam_app/catalog.py expects on the
models release. The printed RemoteFile lines go into catalog.py; the sizes
and SHA-256 are computed from the copies, so they match what gets uploaded.
--link makes hard links instead of copies (same drive only): no extra disk space
for half a gigabyte per model, and the bytes are the same file.
Then upload to the release the catalog entry's base_url names (GigaAM models since
plan 09: models-2; Whisper and the speaker models: models-1), for example:

    gh release upload models-2 OUT_DIR/*
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(folder, out_dir, link=False):
    folder = Path(folder)
    meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    names = ["model.json"] + [entry["name"] for entry in meta["files"].values()]
    print(f"# {meta['name']}")
    for name in names:
        target = out_dir / f"{folder.name}.{name}"
        if link:
            os.link(folder / name, target)
        else:
            shutil.copyfile(folder / name, target)
        size = target.stat().st_size
        if name != "model.json" and size != meta["files"][_role(meta, name)]["size"]:
            raise SystemExit(f"{folder / name} does not match its model.json")
        print(f'RemoteFile("{name}", {size}, "{sha256(target)}"),')


def _role(meta, name):
    return next(role for role, entry in meta["files"].items() if entry["name"] == name)


def main():
    args = sys.argv[1:]
    link = "--link" in args
    args = [arg for arg in args if arg != "--link"]
    if len(args) < 2:
        raise SystemExit(__doc__)
    out_dir = Path(args[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    for folder in args[1:]:
        stage(folder, out_dir, link)


if __name__ == "__main__":
    main()
