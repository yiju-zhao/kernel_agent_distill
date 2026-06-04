#!/usr/bin/env bash
# Rebuild the LEGACY (:10907) NCU KernelGYM on a fresh machine: public clone @ pinned ref + local patches.
set -euo pipefail
DEST="${1:?usage: setup_kernelgym_ncu.sh <dest-dir>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
git clone -b ncu https://github.com/brucexi999/KernelGYM.git "$DEST"
git -C "$DEST" checkout ffd55e9
git -C "$DEST" apply "$HERE/patches/ncu_profile.patch" "$HERE/patches/gpu_diagnostics.patch"
echo "KernelGYM ncu @ ffd55e9 + 2 local patches ready at $DEST"
