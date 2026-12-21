# CPU measurements

All times below include word alignment with **Cohere Transcribe 2 Nano
Q4_K_M**. Comparisons use the same machine and audio on each side.
Model and session creation are outside the timed interval.
The CPU timings below predate the final Q8_K activation
conversion change. That change passed kernel and output checks. Its
additional effect on transcription time has not been measured separately.

## Intel Mac

The reference is the [Zirmeto Mac runtime at `0322ce3`](https://github.com/codemyriad/zirmeto-mac/blob/0322ce354d939479e78cae61c63fe6e2ae7dd907/scripts/fetch-cohere-runtime.py).
Its generic Intel slice disables AVX. The candidate adds the
[optimized Intel slice](README.md#intel-macs) to the same universal library.
Both use the app's alignment patch, its original C bridge, automatic language
selection, verbatim output and two CPU threads.

| Public clip | Generic Intel | Optimized Intel | Speedup |
|---|---:|---:|---:|
| FLEURS English, 10.56 s | 15,704 ms | 1,329 ms | 11.8× |
| JFK, 11 s | 16,335 ms | 1,320 ms | 12.4× |

These are medians of six warm decodes per clip and build. Status, transcript,
words and millisecond timestamps matched in every pass on these two clips.
The host was a 2014 Mac mini with a dual-core Intel Core i5-4308U on
macOS 12.7.6. Apple Clang 13 and SDK 12.1 built the libraries with a macOS
15.0 deployment target. The test exercised the native library on this older
host. It did not run the full app on macOS 15 or execute the Arm64 slice.

To isolate the kernel improvements, a second comparison used the same
upstream source and alignment patch compiled for `x86_64h` without the
Zirmeto optimizations. Over nine warm decodes per clip, FLEURS English
went from 1,839 to 1,306 ms and JFK from 1,861 to 1,326 ms. Both took
about 29% less time. The signed universal library loaded the optimized
Intel slice automatically.

### Recognition checks on Intel Mac

The test used one [FLEURS recording per supported language](https://huggingface.co/datasets/FluidInference/fleurs-full/tree/1cca811bb8ea4d370345f108f00518167040282c)
with index `0000`. These 14 recordings cover Arabic, Chinese, Dutch,
English, French, German, Greek, Italian, Japanese, Korean, Polish,
Portuguese, Spanish and Vietnamese. Compared with the generic Intel
build, all 320 words and all transcripts matched. Timestamp differences
reached 10 ms in Chinese and 20 ms in German.

Six additional fixtures from transcribe.cpp covered German, Spanish,
Indonesian, Russian, JFK and silence. The Spanish fixture had a timestamp
shift of 40 ms. Text differed on the Indonesian and Russian samples,
which are outside the Mac app's supported language list. Across all
20 clips, status, text, words and timestamps matched the stock AVX2
build exactly. This small sample checks for regressions. It cannot establish accuracy.

### Compare Mac builds

Use an Intel Mac with AVX2, Xcode command line tools and Python 3.9 or later.
Set `MAC` to a Zirmeto Mac checkout and `SRC` to the pinned transcribe.cpp
tree. Build the reference before applying the Mac build patch, then build
the candidate with the [Intel instructions](README.md#intel-macs).

```sh
python3 tools/benchmark_mac.py --mac "$MAC" --model weights.gguf \
  --reference build/mac-reference/libtranscribe.dylib \
  --candidate build/mac/libtranscribe.dylib --threads 2 --pairs 2 --passes 3 \
  "$SRC/samples/fleurs-en.wav" "$SRC/samples/jfk.wav"
```

The tool compiles the app's bridge in a temporary directory. Each build runs
in a fresh process. The order alternates A B, B A. Iteration zero is warm-up.
The tool checks the loaded Mach-O subtype, reports wall times and exits
nonzero on any output difference. When the words agree, it reports how
many shifted and the largest shift in milliseconds. It never writes
transcripts. To check a thin generic fallback, pass `--candidate-slice x86_64`. For a single
comparison per clip, use `--pairs 1 --passes 0`.

## Intel Linux

The Linux comparison uses a two-vCPU Hetzner CX23 guest reporting an Intel
Xeon Skylake with AVX-512BW and no VNNI. Both builds selected the Haswell
module. The candidate batches the float32 products and uses AVX-512BW
inside the quantized matrix kernel. This keeps the original AVX2 reduction
order. Enabling AVX-512 across the whole backend slowed both English clips
in a separate trial.

| Public clip | `cef11aa` | Optimized | Less time |
|---|---:|---:|---:|
| FLEURS English, 10.56 s | 1,520.5 ms | 1,291.3 ms | 15.1% |
| JFK, 11 s | 1,527.0 ms | 1,342.5 ms | 12.1% |
| German, 29.34 s | 4,168.7 ms | 3,463.3 ms | 16.9% |

Use the [Linux benchmark procedure](#reproduce-the-comparison) with two
threads, two measured passes, `verbatim` and the three files
`fleurs-en.wav`, `jfk.wav` and `german.wav`. These medians each cover eight
warm decodes. CPU steal was 0.00%. Text, detected language, words and
timestamps matched in clean and verbatim modes on the three clips and on
`ar-long.wav`, `ko-short.wav` and `fleurs-zh.wav`. The staged CPU bundle
also passed the Zirmeto NC loader checks.

### Float32 matrix change on Linux Arm64 and AMD

These separate four-vCPU runs isolate the change to the CTC projection and
word-boundary head. Each pair shows median milliseconds before and after
reusing weights across three frames. The baseline uses the CPU code from
`cef11aa`. The runs used the order below with four threads, three measured
passes and verbatim output. Both clips matched on language, text and timed
words in both styles.

| CPU and plan | FLEURS English | JFK |
|---|---:|---:|
| Neoverse N1, CAX21 | 868.7 → 839.1 | 906.8 → 876.1 |
| EPYC Rome, CX33 in Falkenstein | 444.6 → 430.5 | 456.6 → 454.5 |
| EPYC Rome, CX33 in Nuremberg | 609.2 → 561.0 | 600.0 → 590.2 |
| EPYC Genoa, CPX32 | 375.6 → 367.0 | 378.4 → 375.5 |

Arm64 used about 3.4% less time on each clip. The AMD measurements varied
between hosts and several changes were small relative to run-to-run noise.

## Earlier Linux CPU measurements

These are median transcription times in milliseconds, including word
alignment. Each row compares two builds on the same four-vCPU Hetzner
server. The arrows show the reference time followed by the time at
`8587691`. The reference differs by architecture.

| CPU and plan | FLEURS English (10.56 s) | JFK (11 s) | CPU steal |
|---|---:|---:|---:|
| Neoverse N1, CAX21 (shared) | 2176.1 → 871.8 | 2248.0 → 906.8 | 0.00% |
| EPYC Milan, CCX23 (dedicated) | 489.4 → 479.3 | 493.8 → 483.9 | 0.00% |
| EPYC Genoa, CPX32 (shared) | 709.9 → 695.9 | 726.3 → 707.8 | 0.00% |

The guest reported no CPU steal time during the measured runs. Shared
hosts can still vary. Compare each build with its own reference on the
same machine. These two English clips give a limited picture of performance.

Across the six builds, the transcript, language, words and millisecond
timestamps matched for each clip in both clean and verbatim modes.

On Arm64, the reference is the same revision with
`-DZI_PORTABLE_REFERENCE=ON`. That comparison includes worker reuse, the
fused first convolution, the depthwise kernels and dot-product dispatch.
The Neoverse N1 used ASIMDDP. It does not measure I8MM performance.

On x86-64, the reference is `ba63cc1`, which already includes the fused
first convolution on AVX-512. The change measured here is the depthwise
optimization. Milan selected the Haswell module and Genoa selected the
Cascade Lake module.

## Reproduce the comparison

Use the [pinned build](README.md#build-the-optimized-backend) with
`-DZI_BUILD_BENCHMARK=ON`, the Q4_K_M model, four threads and
the `clean` style. Convert each public fixture from the archive once.

```sh
for clip in fleurs-en jfk; do
  ffmpeg -i "build/src/samples/$clip.wav" -ac 1 -ar 16000 -f f32le "build/$clip.f32"
done
build/linux/zi-benchmark 4 3 clean weights.gguf build/fleurs-en.f32 build/jfk.f32
```

With A as the reference and B as the optimized build, run A B B A B A A B.
Exclude pass zero for each clip in each process. Take the median of the
12 remaining `wallMs` samples per clip and build. Use a release build with
kernel counters disabled. The model SHA-256 was
`96685bb54510d43e6cd7c729d02931a232466721cc4de3cec5d5d4f3438bcf81`.

## Follow-up measurement of convolution input preparation

This separate run compares the optimized backend at `8587691` with the
same build after assigning complete output rows to each worker. The
servers were newly provisioned. Use the paired times within this table
when assessing this change.

| CPU | FLEURS English (ms) | JFK (ms) |
|---|---:|---:|
| Neoverse N1, CAX21 | 858.9 → 849.2 | 889.2 → 883.4 |
| EPYC Milan, CCX23 | 404.7 → 398.9 | 407.8 → 402.6 |

Both guests reported 0.00% CPU steal time. The median reductions of
0.6–1.4% are small relative to run-to-run variation. The timing tool measured
the shared inference API. A separate harness used the
[Go recorder binding](https://github.com/codemyriad/gocassini/blob/2bcce7b43c35d07c6913df05dc70c125503f7e88/cassini-go-recorder/internal/transcribe/cohere_cgo.go)
to load the CPU bundles. For both clips and styles, text, language and
timed words matched the preceding build and agreed across architectures.
