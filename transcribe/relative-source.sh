#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Ninja runs the compiler in build/, next to the extracted src/. Annobin
# records the input argument even when GCC remaps diagnostic locations.
set -euo pipefail

src=$1
shift
args=()
for arg in "$@"; do
  if [[ $arg == "$src/"* ]]; then
    arg="../src/${arg#"$src/"}"
  fi
  args+=("$arg")
done
exec "${args[@]}"
