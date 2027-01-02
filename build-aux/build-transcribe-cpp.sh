#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Build handy-computer/transcribe.cpp v0.6.0 (fcdf11ce, MIT) + bundled ggml 1.1.0 (MIT)
# as a private runtime for Cohere Transcribe 2 Nano Q4_K_M.
# The optional second argument is a pinned source tarball for offline builds.
set -euo pipefail

REPO_URL="${TRANSCRIBE_CPP_URL:-https://github.com/handy-computer/transcribe.cpp.git}"
PIN_COMMIT="${TRANSCRIBE_CPP_COMMIT:-fcdf11ce393741db1bf7a84c9d3b6d74c6684866}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${1:-$ROOT/transcribe/bundle}"
if [[ -n ${TRANSCRIBE_BUILD_DIR:-} ]]; then
  mkdir -p "$TRANSCRIBE_BUILD_DIR"
fi
WORK_DIR=$(mktemp -d "${TRANSCRIBE_BUILD_DIR:-${TMPDIR:-/tmp}}/transcribe-cpp-build.XXXXXX")
CLEAN_WORK="${TRANSCRIBE_KEEP_BUILD:-0}"
if [[ "$CLEAN_WORK" == 1 ]]; then
  echo "Retaining the patched source at $WORK_DIR/src"
fi

cleanup() {
  if [ "$CLEAN_WORK" != "1" ] && [ -d "$WORK_DIR" ]; then
    rm -rf "$WORK_DIR"
  fi
}
trap cleanup EXIT

echo "Building transcribe.cpp @ ${PIN_COMMIT} into ${OUT_DIR}"
if [[ -n ${2:-} ]]; then
  "$ROOT/build-aux/transcribe-cache.sh" --verify "$2"
  mkdir "$WORK_DIR/src"
  tar -xzf "$2" --strip-components=1 -C "$WORK_DIR/src"
else
  git clone --filter=blob:none --no-checkout "$REPO_URL" "$WORK_DIR/src"
  git -C "$WORK_DIR/src" checkout "$PIN_COMMIT"
fi
INFERENCE="$ROOT/third_party/zirmeto-inference"
for file in "$ROOT/build-aux/transcribe-auto-cjk.patch" \
            "$INFERENCE"/patches/{transcribe-cpu-pool,cpu-encoder-cancel,cpu,x86_64,ctc}.patch; do
  patch --batch --fuzz=0 -p1 -d "$WORK_DIR/src" < "$file"
done

vulkan=${3:-OFF}
cmake -S "$INFERENCE" -B "$WORK_DIR/build" -G Ninja \
  -DCMAKE_PROJECT_zirmeto_inference_INCLUDE="$ROOT/transcribe/build-paths.cmake" \
  -DZI_TRANSCRIBE_SOURCE="$WORK_DIR/src" -DZI_COMPACT_CTC=ON \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DZI_VULKAN="$vulkan" \
  -DCMAKE_SHARED_LINKER_FLAGS="${LDFLAGS:-} -Wl,--strip-all" \
  -DCMAKE_MODULE_LINKER_FLAGS="${LDFLAGS:-} -Wl,--strip-all"

# Only build the packaged libraries and the alignment check.
targets=(zirmeto_inference transcribe ggml ggml-base
         ggml-cpu-{x64,sandybridge,haswell,alderlake,cascadelake} zi-ctc)
if [[ $vulkan == ON ]]; then
  targets+=(ggml-vulkan)
fi
cmake --build "$WORK_DIR/build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}" --target "${targets[@]}"

# Check the actual patched aligner before staging any libraries. The test
# needs no model file, network access or GPU.
(cd "$WORK_DIR/build" && ctest -R '^compact-ctc$' --no-tests=error --output-on-failure)

mkdir -p "$OUT_DIR"
install -m 755 "$WORK_DIR/build/lib"/{libzirmeto_inference.so,libtranscribe.so,libggml.so.1,libggml-base.so.1,libggml-cpu-*.so} "$OUT_DIR/"
if [[ $vulkan == ON ]]; then
  install -m 755 "$WORK_DIR/build/lib/libggml-vulkan.so" "$OUT_DIR/"
  # Public JFK clip in the pinned source archive. Only Vulkan needs a startup sample.
  python3 - "$WORK_DIR/src/samples/jfk.wav" "$OUT_DIR/jfk-2s.pcm" <<'PYTHON'
import sys
import wave
from pathlib import Path

with wave.open(sys.argv[1], "rb") as wav:
    Path(sys.argv[2]).write_bytes(wav.readframes(32000))
PYTHON
  printf '%s  %s\n' 3888ae92c9c592212752ff0a9922fee6a225e07b7e0cbb5971577cdfd3d955b2 "$OUT_DIR/jfk-2s.pcm" | sha256sum --check
  chmod 644 "$OUT_DIR/jfk-2s.pcm"
fi
install -m 644 "$WORK_DIR/src/LICENSE" "$OUT_DIR/LICENSE.transcribe.cpp"
install -m 644 "$WORK_DIR/src/ggml/LICENSE" "$OUT_DIR/LICENSE.ggml"
