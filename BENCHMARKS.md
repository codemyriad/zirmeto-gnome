# Cohere Transcribe 2 Nano · CPU benchmarks

The optimized runtime transcribes **11 seconds of speech in 0.38–1.34 seconds**
on the tested CPUs, including word timestamps. These are warm runs with the
Q4_K_M model already loaded.

> [!NOTE]
> **Build coverage** · The latest complete timings cover the optimized CPU
> kernels before the Q8_K conversion update in [`09469ea`](https://github.com/codemyriad/zirmeto-inference/commit/09469ea).
> That update passed correctness checks. Its effect on end-to-end speed is unmeasured.

![CPU throughput with two threads on Intel Mac and Linux, and four on Arm and AMD Linux. Values are in the table below.](docs/cpu-throughput.svg)

## Transcription time

| Platform | CPU | Threads | FLEURS English · 10.56 s | JFK · 11 s | Throughput |
|---|---|---:|---:|---:|---:|
| macOS | Core i5-4308U | 2 | 1,329 ms | 1,320 ms | **8.1×** |
| Linux | Xeon Skylake | 2 | 1,291 ms | 1,343 ms | **8.2×** |
| Linux | Arm Neoverse N1 | 4 | 839 ms | 876 ms | **12.6×** |
| Linux | EPYC Rome · Nuremberg | 4 | 561 ms | 590 ms | **18.7×** |
| Linux | EPYC Rome · Falkenstein | 4 | 431 ms | 455 ms | **24.4×** |
| Linux | EPYC Genoa | 4 | 367 ms | 376 ms | **29.0×** |

Throughput divides 21.56 seconds of audio by the sum of the two median
processing times before rounding. Host load and thread count affect the
result. The two EPYC Rome hosts illustrate how much the same CPU model can vary.

## Intel Mac

**Opt-in for Zirmeto Mac.** The [Mac build patch](README.md#intel-macs)
adds an AVX2 slice that macOS selects automatically on compatible Intel Macs.
The universal library retains the generic Intel fallback and Apple Silicon support.

| Mac runtime | FLEURS English | JFK |
|---|---:|---:|
| [App baseline](https://github.com/codemyriad/zirmeto-mac/blob/0322ce354d939479e78cae61c63fe6e2ae7dd907/scripts/fetch-cohere-runtime.py) · generic Intel | 15,704 ms | 16,335 ms |
| Zirmeto · optimized Intel | 1,329 ms | 1,320 ms |
| **Speedup over app baseline** | **11.8×** | **12.4×** |

The generic build disables AVX. Against stock AVX2, the optimized kernels
take **29% less time** on both clips. These measurements cover the native
runtime through the app’s C bridge. Full-app performance on macOS 15 and
Apple Silicon performance remain unmeasured here.

## Linux

The [Linux backend](README.md#build-the-optimized-backend) selects CPU
kernels at runtime. [Zirmeto NC](README.md#zirmeto-nc-cpu-bundle) can
load the same backend through its Go recorder.

| CPU | Time saved against [`cef11aa`](https://github.com/codemyriad/zirmeto-inference/commit/cef11aa) on the same host |
|---|---|
| Xeon Skylake | **15.1%** on FLEURS English, **12.1%** on JFK and **16.9%** on 29.34 s of German speech |
| Arm Neoverse N1 | **3.4%** on both English clips with ASIMDDP. I8MM has correctness coverage only. |
| EPYC Rome and Genoa | **0.5–7.9%** across hosts and clips. The smaller differences may reflect run-to-run variation. |

## Recognition checks

| Comparison | Result |
|---|---|
| Intel Mac vs stock AVX2 | Identical status, text, words and timestamps across 20 clips. |
| Intel Mac vs generic Intel | All 320 words matched across [14 supported languages](https://huggingface.co/datasets/FluidInference/fleurs-full/tree/1cca811bb8ea4d370345f108f00518167040282c). Timestamps shifted by up to 10 ms in Chinese and 20 ms in German. |
| Additional Mac fixtures vs generic Intel | One Spanish timestamp shifted by 40 ms. Text differed in Indonesian and Russian, both outside the app’s supported languages. |
| Linux vs `cef11aa` | Text, detected language, words and timestamps matched in clean and verbatim modes on six clips on Intel and Arm, and two on AMD. |

These checks compare builds. They do not measure word error rate against human transcripts.

<details>
<summary><strong>Test environment and reproduction commands</strong></summary>

All timed runs use automatic language selection and verbatim output. Each
median excludes model loading, session creation and the first pass per clip.
The model SHA-256 is `96685bb54510d43e6cd7c729d02931a232466721cc4de3cec5d5d4f3438bcf81`.

### Mac

The 2014 Mac mini ran macOS 12.7.6. Apple Clang 13 and SDK 12.1 built
the runtime with a macOS 15 deployment target. Both builds use the app’s
alignment patch. Set `MAC` to the app checkout and `SRC` to the pinned
transcribe.cpp source tree. Build the generic reference first, then
[build the optimized runtime](README.md#intel-macs).

```sh
python3 tools/benchmark_mac.py --mac "$MAC" --model weights.gguf \
  --reference build/mac-reference/libtranscribe.dylib \
  --candidate build/mac/libtranscribe.dylib --threads 2 --pairs 2 --passes 3 \
  "$SRC/samples/fleurs-en.wav" "$SRC/samples/jfk.wav"
```

The generic comparison uses six warm passes per build and clip. The
separate stock AVX2 comparison uses nine. Its medians were 1,839 vs
1,306 ms on FLEURS English and 1,861 vs 1,326 ms on JFK.
For output checks alone, use `--pairs 1 --passes 0`. The bridge tool
reports differences without printing transcripts.

### Linux

Use the [pinned build](README.md#build-the-optimized-backend) with
`-DZI_BUILD_BENCHMARK=ON` and kernel test counters disabled. The Xeon
run used two threads on a Hetzner CX23 with AVX-512BW and no VNNI.

```sh
for clip in fleurs-en jfk german; do
  ffmpeg -i "build/src/samples/$clip.wav" -ac 1 -ar 16000 -f f32le "build/$clip.f32"
done
build/linux/zi-benchmark 2 2 verbatim weights.gguf build/fleurs-en.f32 build/jfk.f32 build/german.f32
```

For Neoverse N1 (CAX21), Rome (CX33) and Genoa (CPX32), use four threads,
three measured passes and the two English clips. These comparisons isolate
the float32 matrix optimization. The Xeon comparison also includes the
AVX-512BW quantized kernel.

Run the reference (A) and optimized build (B) in order A B B A B A A B.
Take the median of `wallMs` for each build and clip, excluding pass zero.
That gives eight measured passes on Xeon and twelve on Arm and AMD.

</details>
