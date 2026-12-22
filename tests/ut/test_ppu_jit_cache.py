# SPDX-License-Identifier: Apache-2.0
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/ci/ppu_jit_cache.sh"
DG = "1.1.0+v1.1.0.ppu2.2.1"
TL = "0.1.7+ppu.1"


def _prepare(tmp_path, dg=DG, tl=TL, image="a", deny_write=False):
    # Only pytest-owned directories can be created or cleaned up, even when
    # the caller has exported PPU_CI_JIT_LOCAL_DIR or a real shared mount.
    site = Path(tempfile.mkdtemp(dir=tmp_path))
    for package, version in (("deep_gemm", dg), ("tilelang", tl)):
        if version is not None:
            info = site / f"{package}-1.dist-info"
            info.mkdir()
            (info / "METADATA").write_text(f"Name: {package}\nVersion: {version}\n")
            (site / f"{package}.py").write_text("raise AssertionError('imported')")
    result = subprocess.run(
        [
            "bash",
            "-ecu",
            """
source "$1"
sandbox=$2
# Isolate package discovery from whatever happens to be installed on the host.
python() {
    "$TEST_PYTHON" -B -c '
import sys, packaging.version
from importlib import metadata
sys.path[:] = [sys.argv.pop(1)]
exec(sys.stdin.read())
' "$TEST_SITE" "$3"
}
mktemp() {
    if [[ "$1" == -d && "$2" == /tmp/ppu-jit-* ]]; then
        command mktemp -d "$sandbox/${2##*/}"
    elif [[ "$DENY_WRITE" == 1 && "$2" == */deepgemm/*/.write-test.* ]]; then
        return 1
    else
        command mktemp "$@"
    fi
}
ppu_prepare_jit_caches "$sandbox/custom root"
bash -eu -c '
    test "$DG_JIT_CACHE_DIR" = "$DG_CACHE_DIR"
    test -d "$TILELANG_TMP_DIR"
    printf "%s\\n" "$DG_JIT_CACHE_DIR" "$TILELANG_CACHE_DIR" "$TILELANG_TMP_DIR"
'
""",
            "test",
            str(SCRIPT),
            str(tmp_path),
        ],
        env={
            "PATH": os.environ["PATH"],
            "TEST_PYTHON": sys.executable,
            "TEST_SITE": str(site),
            "DENY_WRITE": str(int(deny_write)),
            "PPU_CI_RUNTIME_IMAGE_DIGEST": "@sha256:" + image * 64,
            "PPU_CI_JIT_LOCAL_DIR": str(tmp_path / "sentinel"),
            "DG_CACHE_DIR": "stale",
            "TILELANG_CACHE_DIR": "stale",
        },
        check=True,
        capture_output=True,
        text=True,
    )
    return tuple(map(Path, result.stdout.splitlines())), result.stderr


def test_concurrent_setup_and_cross_image_reuse(tmp_path):
    root = tmp_path / "custom root"
    root.mkdir()
    (root / "legacy").touch()
    (tmp_path / "sentinel").mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(lambda img: _prepare(tmp_path, image=img)[0], "ab")
    tile = root / "tilelang" / TL
    assert first == second == (root / "deepgemm" / DG, tile, tile / "tmp")
    (first[0] / "entry").touch()
    pending = first[2] / "staged-kernel"
    pending.write_text("compiled")
    pending.replace(first[1] / "kernel")
    reused, log = _prepare(tmp_path, image="c")
    assert (reused[0] / "entry").exists()
    assert (reused[1] / "kernel").read_text() == "compiled"
    assert f"deepgemm/{DG}" in log and f"tilelang/{TL}" in log
    assert str(root) not in log
    assert (root / "legacy").is_file()
    assert (tmp_path / "sentinel").is_dir()


@pytest.mark.parametrize(
    "dg,tl,changed", [("1.1.0+v1.1.0.ppu2.2.2", TL, 0), (DG, "0.1.8", 1)]
)
def test_only_the_upgraded_package_moves(tmp_path, dg, tl, changed):
    (tmp_path / "custom root").mkdir()
    before, _ = _prepare(tmp_path)
    after, _ = _prepare(tmp_path, dg, tl)
    assert before[changed] != after[changed]
    assert before[1 - changed] == after[1 - changed]
    assert (after[0].name, after[1].name) == (dg, tl)
    assert after[2].parent == after[1]


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize(
    "bad", [None, "", "unknown", "../escape", "1.0+bad/suffix", "1" * 256]
)
def test_bad_metadata_only_disables_one_cache(tmp_path, index, bad):
    root = tmp_path / "custom root"
    root.mkdir()
    versions = [DG, TL]
    versions[index] = bad
    first, log = _prepare(tmp_path, *versions)
    second, _ = _prepare(tmp_path, *versions)
    assert first[index].parent == tmp_path and first[index] != second[index]
    assert first[1 - index] == second[1 - index]
    assert root in first[1 - index].parents
    assert (
        "missing package version" if bad is None else "invalid package version"
    ) in log
    assert not (root / "escape").exists()


@pytest.mark.parametrize("layout", ["missing", "file", "symlink", "tmp", "read-only"])
def test_unusable_mount_or_partition(tmp_path, layout):
    root = tmp_path / "custom root"
    if layout != "missing":
        root.mkdir()
    if layout == "file":
        (root / "deepgemm").touch()
    if layout == "symlink":
        (root / "deepgemm").symlink_to(tmp_path)
    if layout == "tmp":
        tile = root / "tilelang" / TL
        tile.mkdir(parents=True)
        (tile / "tmp").touch()
    (dg, tl, staging), log = _prepare(tmp_path, deny_write=layout == "read-only")
    assert "unavailable" in log
    assert (dg.parent == tmp_path) == (layout != "tmp")
    assert (tl.parent == tmp_path) == (layout in ("missing", "tmp"))
    assert staging.parent == tl
    assert not (tmp_path / DG).exists()
