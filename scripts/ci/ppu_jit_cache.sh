#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Sourced only by workers with the existing Recipe cache mount.

_ppu_jit_version() (
    # Use the workload interpreter (including a bisect venv), without letting
    # the checkout or a runner PYTHONPATH shadow the installed wheels.
    cd /tmp || exit 1
    unset PYTHONPATH
    python -B - "$1" <<'PY'
import re
import sys
from importlib import metadata

from packaging.version import InvalidVersion, Version

try:
    raw = metadata.version(sys.argv[1])
    if not raw or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.!+_-]{0,254}", raw):
        raise InvalidVersion()
    Version(raw)
except metadata.PackageNotFoundError:
    print("missing")
except (TypeError, ValueError):
    print("invalid")
else:
    # Preserve the full installed spelling, including local build suffixes.
    print(raw)
PY
)

_ppu_writable_jit_dir() {
    local dir=$1 probe
    # The mount requires trusted writers. Reject accidental links in the
    # layout, but this does not defend against another writer racing us.
    [[ ! -L "$dir" ]] && mkdir -p -- "$dir" && [[ ! -L "$dir" ]] || return 1
    probe=$(mktemp -- "$dir/.write-test.XXXXXXXX") && rm -f -- "$probe"
}

_ppu_jit_dir() {
    local root=$1 library=$2 version reason dir
    if ! version=$(_ppu_jit_version "$3"); then
        reason='metadata lookup failed'
    elif [[ "$version" == missing || "$version" == invalid ]]; then
        reason="$version package version"
    elif [[ ! "$version" =~ ^[a-zA-Z0-9][a-zA-Z0-9.!+_-]*$ ]]; then
        reason='invalid metadata output'
    elif [[ "$root" != /* || ! -d "$root" || "$root" == / ]]; then
        reason='cache mount unavailable or invalid'
    else
        dir="$root/$library/$version"
        if [[ ! -L "$root/$library" ]] &&
            _ppu_writable_jit_dir "$dir" 2>/dev/null &&
            { [[ "$library" != tilelang ]] || _ppu_writable_jit_dir "$dir/tmp" 2>/dev/null; }; then
            printf 'PPU JIT cache: persistent <cache-root>/%s/%s\n' "$library" "$version" >&2
            printf '%s\n' "$dir"
            return
        fi
        reason='cache partition unavailable or unwritable'
    fi
    # Private to this disposable container, even when TMPDIR points at NAS.
    printf 'PPU JIT cache: %s local (%s)\n' "$library" "$reason" >&2
    dir=$(mktemp -d "/tmp/ppu-jit-$library.XXXXXXXX") || return 1
    if [[ "$library" == tilelang ]]; then
        mkdir -- "$dir/tmp" || return 1
    fi
    printf '%s\n' "$dir"
}

ppu_prepare_jit_caches() {
    local root='' dg tl
    if [[ "$1" == /* ]]; then
        root=$(realpath -- "$1" 2>/dev/null) || root=''
    fi
    dg=$(_ppu_jit_dir "$root" deepgemm deep_gemm) || return 1
    tl=$(_ppu_jit_dir "$root" tilelang tilelang) || return 1
    # TileLang publishes UUID-named files with os.replace on the same filesystem.
    export DG_JIT_CACHE_DIR="$dg" DG_CACHE_DIR="$dg"
    export TILELANG_CACHE_DIR="$tl" TILELANG_TMP_DIR="$tl/tmp"
}
