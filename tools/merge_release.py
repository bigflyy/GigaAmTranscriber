"""Join the release folders of the Windows and the Linux build into one.

    python tools/merge_release.py WINDOWS LINUX OUT

Both hold SHA256SUMS.txt and THIRD_PARTY_LICENSES.zip (folders windows/ and linux/ inside);
OUT gets one of each and every other file unchanged, checked against its build's sums.
"""

import hashlib
from pathlib import Path
import shutil
import sys
import zipfile

SUMS, LICENCES = "SHA256SUMS.txt", "THIRD_PARTY_LICENSES.zip"


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def merge(parts, out):
    out.mkdir(parents=True)
    with zipfile.ZipFile(out / LICENCES, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as merged:
        for part in parts:
            for line in (part / SUMS).read_text(encoding="utf-8").splitlines():
                digest, name = line.split("  ", 1)
                if sha256(part / name) != digest:
                    raise SystemExit(f"merge_release: {part / name} does not match {SUMS}")
                if name != LICENCES:
                    if (out / name).exists():
                        raise SystemExit(f"merge_release: two files named {name}")
                    shutil.copy2(part / name, out / name)
            with zipfile.ZipFile(part / LICENCES) as archive:
                for info in archive.infolist():
                    merged.writestr(info, archive.read(info))
    names = sorted(path.name for path in out.iterdir())
    (out / SUMS).write_text("".join(f"{sha256(out / name)}  {name}\n" for name in names),
                            encoding="utf-8", newline="\n")
    return names


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    for name in merge([Path(sys.argv[1]), Path(sys.argv[2])], Path(sys.argv[3])):
        print(name)
