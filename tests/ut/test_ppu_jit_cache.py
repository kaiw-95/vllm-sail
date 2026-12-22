# SPDX-License-Identifier: Apache-2.0
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/ci/ppu_jit_cache.sh"
DIGEST = "@sha256:" + "a" * 64


def _prepare(root, digest):
    result = subprocess.run(
        [
            "bash",
            "-ecu",
            """
source "$1"
trap 'rm -rf -- "${PPU_CI_JIT_LOCAL_DIR:-}"' EXIT
ppu_prepare_jit_caches "$2" "$3"
bash -eu -c '
    test "$DG_JIT_CACHE_DIR" = "$DG_CACHE_DIR"
    test -d "$TILELANG_TMP_DIR"
    printf "%s\n" "$DG_JIT_CACHE_DIR" "$TILELANG_CACHE_DIR" "$TILELANG_TMP_DIR"
'
""",
            "test",
            str(SCRIPT),
            str(root),
            digest,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return tuple(map(Path, result.stdout.splitlines())), result.stderr


def test_cache_reuses_both_libraries_and_isolates_changed_digests(tmp_path):
    root = tmp_path / "custom root"
    root.mkdir()
    old = root / "legacy-dg-entry"
    old.touch()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(lambda _: _prepare(root, DIGEST)[0], range(2))
    base = root.resolve() / "jit-cache-v1" / ("sha256-" + "a" * 64)
    assert (
        first
        == second
        == (
            base / "deepgemm",
            base / "tilelang",
            base / "tilelang-tmp",
        )
    )
    # Older TileLang releases publish from TILELANG_TMP_DIR using os.replace.
    pending = first[2] / "staged-kernel"
    pending.write_text("compiled")
    pending.replace(first[1] / "kernel")
    assert (second[1] / "kernel").read_text() == "compiled"
    for library in first[:2]:
        (library / "entry").touch()
    reused, _ = _prepare(root, DIGEST)
    changed, log = _prepare(root, "@sha256:" + "b" * 64)
    assert all((path / "entry").exists() for path in reused[:2])
    assert all(not (path / "entry").exists() for path in changed[:2])
    assert set(reused).isdisjoint(changed)
    assert "persistent" in log and str(root) not in log
    assert old.is_file()


@pytest.mark.parametrize(
    "digest,layout",
    [
        ("", "empty"),
        ("@sha256:invalid", "empty"),
        (DIGEST, "missing"),
        (DIGEST, "file"),
        (DIGEST, "symlink"),
    ],
)
def test_unusable_partition_falls_back_to_a_fresh_local_cache(tmp_path, digest, layout):
    root = tmp_path / "nas"
    if layout != "missing":
        root.mkdir()
    if layout == "file":
        (root / "jit-cache-v1").touch()
    if layout == "symlink":
        (root / "jit-cache-v1").symlink_to(tmp_path)
    first, log = _prepare(root, digest)
    second, _ = _prepare(root, digest)
    assert "PPU JIT cache: local" in log
    assert set(first).isdisjoint(second)
    assert first[0].parent == first[1].parent == first[2].parent
    assert root not in first[0].parents
    assert not (tmp_path / ("sha256-" + "a" * 64)).exists()
