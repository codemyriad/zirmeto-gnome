# Zirmeto Inference

Zirmeto is a privacy-focused app for recording and transcribing audio.
With a model installed, you can turn a recording into text offline without
sending the audio to a server.

This repository speeds up **Cohere Transcribe 2 Nano** inference in
Zirmeto’s native apps. The GNOME and Android apps use the same C11 API
to run the quantized Q4_K_M model on the CPU and get back a transcript
with word timestamps. Zirmeto NC can load the same CPU backend on Linux
x86-64 and Arm64. For Mac and iOS, this repository exports patches to
transcribe.cpp for the CPU decoder, Arm kernels and Metal shader loading.
The [Intel Mac build](#intel-macs) adds a CPU path for AVX2-capable Macs.

The apps handle recording, model downloads and verification, speech
detection and transcript display. This library takes audio samples and
a local model. Parakeet runs separately through sherpa-onnx.

## Working on inference

- [Build the optimized backend](#build-the-optimized-backend) to test the CPU optimizations on Linux.
- [Build a CPU bundle for Zirmeto NC](#zirmeto-nc-cpu-bundle) for the Nextcloud recorder.
- [Link an existing library](#build-with-an-existing-library) if you already have transcribe.cpp.
- [Check output and cancellation](#results-and-tests) or [benchmark local recordings](#measure-the-shared-cpu-path).
- Update the [GNOME and Android apps](#updating-the-gnome-and-android-apps) or [Apple apps](#updating-the-apple-apps).

## Build with an existing library

Supply matching transcribe.cpp 0.6.0 headers and libraries. This mode does
not patch the supplied backend. A parent CMake project may instead define
the `transcribe` target, add this directory and link `Zirmeto::Inference`.

```sh
cmake -S . -B build -DBUILD_SHARED_LIBS=ON \
  -DTRANSCRIBE_INCLUDE_DIR="$BASE/src/include" \
  -DTRANSCRIBE_LIBRARY="$BASE/lib/libtranscribe.so"
cmake --build build
ctest --test-dir build --output-on-failure
```

## Build the optimized backend

The apps pin [transcribe.cpp 0.6.0 with ggml 1.1.0](https://github.com/handy-computer/transcribe.cpp/tree/fcdf11ce393741db1bf7a84c9d3b6d74c6684866).
Apply the app's mixed-script alignment patch to the clean extracted tree
first when building for the app. Each app keeps its existing transcript and
cache compatibility rules. The CPU patches then apply with no fuzz.
For a native Linux build on x86-64 or Arm64, run

```sh
set -eu
mkdir -p build
rev=fcdf11ce393741db1bf7a84c9d3b6d74c6684866
curl -fL "https://github.com/handy-computer/transcribe.cpp/archive/$rev.tar.gz" -o build/source.tar.gz
echo '2549f11a50447b95db742844b0c1f7c9eb4a9fa9408aa23ff800e34aa7a1a8a2  build/source.tar.gz' | sha256sum -c -
mkdir -p build/src
tar -xzf build/source.tar.gz --strip-components=1 -C build/src
case "$(uname -m)" in
  x86_64|amd64) arch=x86_64 ;;
  aarch64|arm64) arch=arm64 ;;
  *) echo "Unsupported CPU" >&2; exit 1 ;;
esac
for patch in transcribe-cpu-pool cpu-encoder-cancel cpu "$arch"; do
  patch --batch --fuzz=0 -p1 -d build/src < "patches/$patch.patch"
done
cmake -S . -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DZI_TRANSCRIBE_SOURCE="$PWD/build/src"
cmake --build build/linux --parallel 4
ctest --test-dir build/linux --output-on-failure
```

Both Linux builds produce `build/linux/lib/libzirmeto_inference.so`.
On x86-64, keep the library together with its sibling libraries and CPU
modules. ggml selects a module at runtime, including a baseline without AVX.
On Arm64, the shared library contains the backend and all three CPU paths.
Neither architecture requires GPU drivers.

Android uses the same four patches as Linux Arm64 with the NDK toolchain.
Its static archive links into the application's JNI library.

### Arm64 CPU selection

On Linux Arm64 and Android, ggml checks CPU features at initialization.
Baseline Armv8 devices use NEON. With `HWCAP_ASIMDDP`, ggml uses dot products for
Q4_K and Q5_K vectors and four-frame tiles. If `HWCAP2_I8MM` is also set,
eligible tiles instead use signed 8-bit matrix multiplication (SMMLA).
Single-token decoding keeps the dot product path. Only the separate
matrix object compiles with `+i8mm`.

For paired benchmarks, `-DZI_DOTPROD_REFERENCE=ON` leaves out the I8MM
object. `-DZI_PORTABLE_REFERENCE=ON` disables the Arm64 CPU overrides.
For a normal build both switches are off.

To check dispatch and numerical parity, configure a separate Arm64 build
with `-DZI_KERNEL_TESTS=ON`. Run CTest natively or use QEMU with a Linux
Arm64 sysroot. For example, with the Debian cross toolchain sysroot, run

```sh
for cpu in cortex-a53 cortex-a76 max; do
  qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu "$cpu" build/linux/check-cohere-kernels
done
```

These profiles exercise NEON, dot products and I8MM respectively. Measure
performance on native hardware with the test counters disabled.

### CPU optimizations

The standalone `transcribe-cpu-pool.patch` reuses a ggml worker pool across
the graphs in one CPU decode and releases it on return. It is also suitable
for mixed Metal and CPU builds because it skips non-CPU backends.
`cpu-encoder-cancel.patch` lets the CPU backend poll between encoder
graph nodes. It removes the callback before returning from the encoder,
including on failure, so another session can safely use the model.

The `cpu.patch` file exposes a fused first convolution through the active CPU
backend. AVX2, AVX-512 and NEON each reproduce the reduction order of
their own original kernel. Other CPU variants use ggml's normal convolution.

On Linux x86-64, Linux Arm64 and the optimized Intel Mac build, the backend
specializes the next two depthwise convolutions for 64- and 32-column
inputs. They handle the left edge separately so the compiler can
vectorize across output positions while
preserving the order of the nine products. Other shapes use ggml's
general implementation.

On Linux Arm64 and the AVX2-capable Linux and Mac builds, the CPU backend
finds the positive and negative peaks of each Q8_K activation block in
parallel. Ties use ggml's original routine to preserve the sign of the first
peak. AVX2 also packs the codes and computes their sums in vectors. Kernel
tests compare every byte of the resulting blocks with ggml's reference.

The Haswell and Alder Lake modules and the Intel Mac AVX2 build pack 16
frames together for Q4_K and Q5_K products. Each eight-byte slice of weights
is shared by all 16 frames. Integer products fit in signed 16-bit lanes
before scaling and summation.
The minimum correction and both fused floating-point operations follow
ggml's AVX2 order. On CPUs with AVX-512F and AVX-512BW, the same packed
data feeds a wider inner loop. This helps Skylake Xeons that lack VNNI.
The Linux Cascade Lake module retains ggml's AVX-512 VNNI kernels.
Tests compare partial bands, multiple K blocks and routed matrices with
ggml's reference path at several thread counts.

The CTC projection and word-boundary head can have row counts that
tinyBLAS cannot tile. On AVX2, AVX-512 and Linux Arm64, the CPU backend
reuses each float32 weight vector across three frames for these matrices.
The reduction order matches ggml's vector dot product. The tests check
the result byte for byte, including partial rows and leftover frames.

On Linux and the optimized Intel Mac build, workers also prepare complete
rows for the pointwise convolutions and the five-tap word-boundary
convolutions. Each worker writes adjacent channels together, reducing
cache contention.

## Zirmeto NC CPU bundle

[Zirmeto NC](https://github.com/codemyriad/gocassini) loads the transcribe.cpp
C API directly from its Go recorder. After building the optimized backend
above, stage a CPU bundle in a fresh directory on the target architecture.

```sh
cmake --install build/linux --component nc-cpu --prefix "$PWD/build/nc-cpu"
export CASSINI_TRANSCRIBE_BUNDLE="$PWD/build/nc-cpu"
```

Set the variable in the **CPU recorder process** using the path visible
inside its container. Leave `CASSINI_TRANSCRIBE_LIB` unset because it takes
precedence. Keep the CUDA runtime separate. Build against a Linux userspace
compatible with the deployment image.

Ship the entire directory, including symlinks. On x86-64, ggml discovers CPU
modules next to `libtranscribe.so`. On Arm64, the single shared library
exports the same ABI and includes all kernels. The `nc-load` test opens
the staged bundle and checks the symbols, ABI sizes and initialization.

## Experimental Linux GPU backends

Linux x86-64 source builds can add ggml modules alongside the CPU variants.
Use the patched source above, CMake 3.19 or later, Vulkan development
headers and loader, glslc and SPIRV-Headers. See the [RTX 5060 results and
paired commands](BENCHMARKS.md#experimental-linux-vulkan-on-a-physical-rtx-5060).

```sh
cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DZI_TRANSCRIBE_SOURCE="$PWD/build/src" -DZI_VULKAN=ON -DZI_BUILD_BENCHMARK=ON
cmake --build build/vk --parallel 3
ctest --test-dir build/vk --output-on-failure
python3 tools/select_backend.py build/vk build/model build/src/samples/jfk.wav \
  build/clean-recording.json --workload recording --style clean --threads 4
```

Supply a verified local Nano Q4_K_M GGUF at `build/model`. Run selection
offline during setup or on a worker. Pass its stdout (trimmed) to
`zi_open_backend(path, threads, backend, &session)` in a fresh worker.
Use a separate cache file per workload and style. The selector checks
the public WAV digest before decoding, runs each backend in a subprocess
and rejects crashes, timeouts, fallback and differences from direct CPU
output. It never needs a user recording. It estimates one 3-second
`phrase` or a `recording` of ten 22-second windows from open, first
decode and median repeat cost. Cache identity includes model and bundle
digests, driver and device inventory, CPU, environment and settings.
Missing inventory tools or failed qualification keep CPU available.
Use `--cpu` to skip probes or delete the cache to remeasure.

Optional `-DZI_CUDA=ON` (nvcc) and `-DZI_HIP=ON` (ROCm) enable the pinned
native modules for comparison. Selection uses vulkaninfo, nvidia-smi or
rocminfo and modinfo as applicable and tests the first device of each
backend. A missing or empty probe skips only that backend. Leave device
visibility at defaults. These experiments do not change the NC CPU bundle,
NC's explicit CUDA deployment, Android or Apple builds.

The first adapter open fixes discovery to CPU plus the requested compiled
backend. Use `zi_open_cohere` or request `cpu` first for driver-free
operation. A later request cannot expand discovery. Keep the verified
model at a stable absolute path until close. On backend, allocation or
unimplemented-operation errors the adapter discards GPU state and retries
once on CPU. Cancellation suppresses retry and publication. Inspect
`zi_backend`, `zi_device` and `zi_message(zi_fallback_status(session))`
after open and each run. The benchmark logs placement on stderr and
records actual backend and numeric fallback status per pass. Use a
separate worker process for GPU inference so a fatal driver crash can be
handled by the host. A host should discard incomplete output and restart
on CPU only if the job is still active.

## Results and tests

The ABI and ownership rules are in [inference.h](inference.h). Opening the
first session with zi_open_cohere fixes discovery to CPU for the process.
Use a dedicated worker when another library needs a different allowlist. A session
can process multiple clips. Serialize its calls except for `zi_cancel`, join
a running call before `zi_close`, and use `zi_clear_cancel` before reuse.
Partial results on truncation or repetition are available with their status.
Failed and cancelled calls invalidate the previous transcript. No input or
word text is copied by the shared adapter.

CTest runs the smoke test without weights. Set `ZI_TEST_GGUF` to a trusted
local GGUF and `ZI_TEST_PCM` to a short spoken clip (up to 30 seconds,
16 kHz mono float32 little-endian without a WAV header) to enable the parity
test. It compares the direct backend with the shared API including both
styles, text-only output, every timed word, pre-armed cancellation and reuse.
Patched CPU builds also test in-flight cancellation by callback during encoding.
The tests never download weights. The apps also run `tests/x86_64.cpp`
and `tests/arm64.c` with synthetic tensors to check the packaged CPU paths.

## Measure the shared CPU path

See the [benchmark results](BENCHMARKS.md) for Android, iOS, macOS and Linux.

Configure a standalone Linux or Android build with `-DZI_BUILD_BENCHMARK=ON`.
Use an already verified local GGUF and one or more spoken clips in the same
raw float32 format as the parity test. These commands run six measured
passes per clip on Linux with four threads.

```sh
cmake --build build/linux --target zi-benchmark
build/linux/zi-benchmark 4 6 clean weights.gguf short.f32 long.f32 > clean.jsonl
```

The Android target links statically. Run it in an isolated test directory
on the phone with the same arguments. Choose `clean` or `verbatim` and 1 to
1,000 passes. Standard output contains one JSON record for opening the model,
then one per clip and pass. Pass 0 is the warm-up for that clip. Later passes
must match the warm-up's language, transcript, words and millisecond times.
Treat a nonzero exit as a failed comparison. No recognized text, filenames
or audio are written to the report.

`wallMs` and `cpuMs` measure the call to `zi_run`, including word alignment.
Process CPU time sums work across threads. Input reads and comparison of
results are outside both timers. For comparisons between builds, alternate
their order and compare medians for identical settings and inputs. Use the
app benchmarks to include JNI, worker startup or the voice activity detector.

## Updating the GNOME and Android apps

The two application repositories carry the same source revision as a
squashed Git subtree at `third_party/zirmeto-inference`. This keeps release
tarballs and offline builds self-contained. Make changes here first. From
a clean application checkout update the pin with

```sh
git subtree pull --prefix=third_party/zirmeto-inference ../zirmeto-inference main --squash
```

Rebuild both apps, run the CPU checks, and compare the same clips against
the previous version before shipping a new revision.

## Updating the Apple apps

The Apple apps verify and apply pinned patches before compiling each runtime
slice. The exporter refreshes the CPU and Metal patches and preserves
app-owned patches, including mixed-script word alignment. To enable Intel
acceleration for the first time, follow [Intel Macs](#intel-macs) below.
For routine updates, run these commands from this checkout.

```sh
python3 tools/export_apple.py ../zirmeto-mac ../zirmeto-ios
python3 tools/export_apple.py --check ../zirmeto-mac ../zirmeto-ios
```

### Intel Macs

The Mac app normally builds one generic Intel slice with AVX disabled.
Apply the [Mac build patch](patches/zirmeto-mac-intel.patch) once in a
clean Zirmeto Mac checkout to add `x86_64h`. Then export the pinned
inference sources and rebuild the runtime on macOS.

```sh
MAC=../zirmeto-mac
git -C "$MAC" apply "$PWD/patches/zirmeto-mac-intel.patch"
python3 tools/export_apple.py "$MAC"
python3 tools/export_apple.py --check "$MAC"
python3 "$MAC/scripts/fetch-cohere-runtime.py" --output build/mac
xcrun lipo -archs build/mac/libtranscribe.dylib
```

The resulting library contains `arm64` with Metal and CPU support, the
generic `x86_64` fallback and `x86_64h` with AVX2, FMA and F16C.
[Apple's loader](https://github.com/apple-oss-distributions/dyld/blob/main/mach_o/GradedArchitectures.cpp#L109-L148)
selects the Intel subtype at load time. Each slice builds separately with
`GGML_NATIVE=OFF`. The app still loads one library and chooses the CPU
backend on Intel. The exporter only adds `transcribe-x86_64.patch` when the
Mac manifest requests `x86_64h`. In checkouts that test the exact patch
list, include it after `transcribe-arm64.patch`.

To check the kernels on an AVX2 Intel Mac, set `SRC` to the patched
transcribe.cpp source tree and run

```sh
cmake -S "$SRC" -B build/intel-check -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=x86_64h -DGGML_NATIVE=OFF \
  -DTRANSCRIBE_X86_CONSERVATIVE=ON -DTRANSCRIBE_BUILD_SHARED=OFF \
  -DTRANSCRIBE_METAL=OFF -DTRANSCRIBE_USE_OPENMP=OFF -DZI_KERNEL_TESTS=ON
cmake --build build/intel-check --target check-cohere-kernels --parallel 4
build/intel-check/check-cohere-kernels
```

Compare both runtimes through the Mac bridge before updating the signed
bundle. Set `MAC` to the app checkout and `SRC` to the pinned transcribe.cpp
tree. Build the reference before applying the Intel patch.

```sh
python3 tools/benchmark_mac.py --mac "$MAC" --model weights.gguf \
  --reference build/mac-reference/libtranscribe.dylib \
  --candidate build/mac/libtranscribe.dylib --threads 2 --pairs 2 --passes 3 \
  "$SRC/samples/fleurs-en.wav" "$SRC/samples/jfk.wav"
```

For output checks alone, use `--pairs 1 --passes 0`. The bridge tool
reports differences without printing transcripts. Changing the instruction
set can affect word timings even when transcript text agrees.

### Apple Silicon

The Apple builds check `hw.optional.arm.FEAT_DotProd` before using the
separate dot product object. A failed probe keeps the original code.
The specialized functions handle one row at a time, so ggml builds using
two-row I8MM kernels retain those kernels.

On Apple Silicon, set `SRC` to the freshly patched transcribe.cpp tree and
run the same synthetic CPU checks as Android. Use a separate test build
because it counts packed matrix calls. Release builds omit the counters.

```sh
cmake -S "$SRC" -B build/apple-check -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DGGML_NATIVE=OFF \
  -DTRANSCRIBE_BUILD_SHARED=OFF -DTRANSCRIBE_METAL=ON \
  -DTRANSCRIBE_USE_OPENMP=OFF -DGGML_METAL_EMBED_LIBRARY=ON -DZI_KERNEL_TESTS=ON
cmake --build build/apple-check --target check-cohere-kernels check-apple-metal --parallel 4
build/apple-check/check-cohere-kernels
build/apple-check/check-apple-metal
```

Benchmark CPU and Metal independently with the same warm-up and input order.
Compare language, transcript and timed words against the baseline for that
backend.

The embedded Metal build compiles 14 of ggml's 37 libraries up front,
including the dense matrix products used by Nano. The first request for a
missing function compiles the remaining libraries and the full matrix types
under the existing pipeline lock. The dispatch index then includes every
successfully compiled function. Neither the shader arithmetic nor the
precompiled metallib path changes. The Metal check requests a deferred
pipeline from two concurrent callers after the initial autorelease pool
drains, then checks that the original pipeline is still cached.

For Metal startup measurements, time model and session creation separately
from the first transcription. Metal caches shader compilations across processes.
Compare warm launches and fresh compilations separately. To exercise the
deferred path in a temporary build, add `GGML_METAL_LIB_SOFTMAX` to the deferred
set in `ggml-metal-device.m`. Confirm that exactly one deferred batch loads
and that the resulting timed words still match the standard Metal build.

## Continuous integration

The fleet looks for a workflow named `CI` on every pull request and push to
`main`. It runs the offline Apple export tests and the Linux x86-64 Release
build above, including the archive checksum and zero-fuzz patch checks.
CTest covers smoke, CPU kernels and installation and loading of the NC
bundle. Model parity stays local and optional (see [Results and tests](#results-and-tests)).
CI needs no model, private recording, GPU or repository secret.

For the first merge, give the fleet coordinator the reviewed PR head SHA
and its successful CI run. The fleet also expects a successful CI run
on the current `main` branch. If that check has no baseline,
leave the merge blocked for coordinator resolution. Keep both gates enabled.
Verify the first `main` push run succeeds before merging dependent work.
