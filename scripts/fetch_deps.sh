#!/bin/zsh
# Vendor PrismML's mlx-swift fork (1-bit kernels) into Vendor/mlx-swift.
#
# Why vendor instead of a normal SwiftPM URL dependency: from commit 4026556
# onward the fork's `mlx-c` submodule points at github.com/PrismML-Eng/mlx-c,
# which is not public, so SwiftPM can't clone it (and git pops up password
# prompts). The pinned mlx-c commit is also published at bri-prism/mlx-c, so
# we clone the fork ourselves and redirect that one submodule.
#
# The commit we need includes the OSLog fix (upstream mlx-swift #491) without
# which iOS apps die at launch with "Symbol not found: os.Logger.isEnabled".
set -euo pipefail

FORK_URL="https://github.com/PrismML-Eng/mlx-swift"
FORK_COMMIT="2a673fa8324ca9900f37445db1f66f4400e4af15"   # prism branch, 2026-10-01
MLXC_PUBLIC_URL="https://github.com/bri-prism/mlx-c.git"

ROOT="${0:A:h:h}"
DEST="$ROOT/Vendor/mlx-swift"
export GIT_TERMINAL_PROMPT=0   # never ask for credentials; fail instead

if [[ -d "$DEST/.git" ]] && [[ "$(git -C "$DEST" rev-parse HEAD)" == "$FORK_COMMIT" ]]; then
  echo "Vendor/mlx-swift already at $FORK_COMMIT"
else
  rm -rf "$DEST"
  mkdir -p "$DEST"
  git -C "$DEST" init -q
  git -C "$DEST" remote add origin "$FORK_URL"
  git -C "$DEST" fetch -q --depth 1 origin "$FORK_COMMIT"
  git -C "$DEST" checkout -q FETCH_HEAD
fi

git -C "$DEST" submodule init
git -C "$DEST" config submodule.submodules/mlx-c.url "$MLXC_PUBLIC_URL"
git -C "$DEST" submodule update --depth 1 --recursive
git -C "$DEST" submodule status
echo "mlx-swift fork ready at $DEST"
