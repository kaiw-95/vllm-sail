#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Sourced by the Recipe runtime launchers before any workload imports.

ppu_prepare_jit_caches() {
    local root=$1 digest=$2 base reason
    if [[ ! "$digest" =~ ^@sha256:[0-9a-f]{64}$ ]]; then
        reason='no verified runtime image digest'
    elif [[ "$root" != /* ]] || ! root=$(realpath -- "$root" 2>/dev/null) ||
        [[ ! -d "$root" || "$root" == / || "$root" == *:* ]]; then
        reason='cache mount unavailable or invalid'
    else
        base="${root%/}/jit-cache-v1/sha256-${digest#@sha256:}"
        if _ppu_writable_jit_partition "$base" 2>/dev/null; then
            printf 'PPU JIT cache: persistent <cache-root>/jit-cache-v1/sha256-%s/{deepgemm,tilelang}\n' \
                "${digest#@sha256:}" >&2
        else
            reason='cache partition unavailable or unwritable'
        fi
    fi
    if [[ -n "${reason:-}" ]]; then
        # Keep the fallback on the container filesystem even if TMPDIR is on NAS.
        PPU_CI_JIT_LOCAL_DIR=$(mktemp -d /tmp/ppu-jit-cache.XXXXXXXX) || return 1
        base="$PPU_CI_JIT_LOCAL_DIR"
        mkdir -- "$base/deepgemm" "$base/tilelang" "$base/tilelang-tmp" || return 1
        printf 'PPU JIT cache: local (%s)\n' "$reason" >&2
    fi

    export DG_JIT_CACHE_DIR="$base/deepgemm" DG_CACHE_DIR="$base/deepgemm"
    # TileLang releases that use TILELANG_TMP_DIR publish UUID-named files
    # with os.replace(), which requires the same filesystem as the cache.
    export TILELANG_CACHE_DIR="$base/tilelang" TILELANG_TMP_DIR="$base/tilelang-tmp"
}

_ppu_writable_jit_partition() {
    local base=$1 dir probe
    # Refuse unexpected links in the layout. The mount still requires trusted
    # writers. This check does not defend against writers racing us.
    for dir in "${base%/*}" "$base" "$base/deepgemm" "$base/tilelang" "$base/tilelang-tmp"; do
        [[ ! -L "$dir" ]] && mkdir -p -- "$dir" && [[ ! -L "$dir" ]] || return 1
    done
    for dir in "$base/deepgemm" "$base/tilelang" "$base/tilelang-tmp"; do
        # A real create checks permissions on the mount, including root squash.
        probe=$(mktemp -- "$dir/.write-test.XXXXXXXX") && rm -f -- "$probe" || return 1
    done
}
