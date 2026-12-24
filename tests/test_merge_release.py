"""tools/merge_release.py: one release folder from the Windows and the Linux build."""
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import merge_release  # noqa: E402


def part(folder, system, name):
    folder.mkdir()
    (folder / name).write_bytes(system.encode())
    with zipfile.ZipFile(folder / merge_release.LICENCES, "w") as archive:
        archive.writestr(f"{system}/LICENSE.txt", system)
    sums = "".join(f"{merge_release.sha256(folder / item)}  {item}\n" for item in (name, merge_release.LICENCES))
    (folder / merge_release.SUMS).write_text(sums)
    return folder


def test_merge_joins_files_sums_and_licences(tmp_path):
    parts = [part(tmp_path / "w", "windows", "app.zip"), part(tmp_path / "l", "linux", "app.tar.gz")]
    out = tmp_path / "out"
    assert merge_release.merge(parts, out) == ["THIRD_PARTY_LICENSES.zip", "app.tar.gz", "app.zip"]
    with zipfile.ZipFile(out / merge_release.LICENCES) as archive:
        assert archive.namelist() == ["windows/LICENSE.txt", "linux/LICENSE.txt"]
    for line in (out / merge_release.SUMS).read_text().splitlines():
        digest, name = line.split("  ")
        assert merge_release.sha256(out / name) == digest


def test_a_damaged_file_stops_the_merge(tmp_path):
    folder = part(tmp_path / "w", "windows", "app.zip")
    (folder / "app.zip").write_bytes(b"cut")
    with pytest.raises(SystemExit, match="does not match"):
        merge_release.merge([folder], tmp_path / "out")
