# Zirmeto transcription speed

## GPU and TPU performance

In an experimental Linux Vulkan build, the **NVIDIA GeForce RTX 5060 GPU**
reached **277.9× real time** on repeated 22-second clips, **5.7×** the
throughput of the Ryzen 5 7600 in the same machine. For the first Clean
transcript, the CPU finished sooner at **495 ms** versus **7.10 s** on GPU.

![Warm speed relative to each device’s CPU. RTX 5060 GPU 5.7×, Pixel 10 Pro TPU 3.7×, M4 GPU 2.1×, iPhone 16 GPU 1.8× and Adreno 732 GPU 0.26×.](docs/accelerator-speed.svg)

| Device | Accelerator | CPU speed | Accelerator speed |
|---|---|---:|---:|
| [GeForce RTX 5060 + Ryzen 5 7600](#linux--nvidia-geforce-rtx-5060) | GPU · Vulkan | 48.8× | **277.9×** |
| Apple M4 | GPU · Metal | 43.0× | **90.6×** |
| [Pixel 10 Pro · Tensor G5](#pixel-10-pro--tensor-g5-tpu) | TPU + CPU | 9.6× | **35–36×** |
| iPhone 16 | GPU · Metal | 15.9× | **28.3×** |
| [iPlay 70 mini Ultra · Adreno 732](#android--adreno-732-gpu) | GPU · Vulkan | **16.3×** | 4.3× |

The table shows **multiples of real time** for Cohere Transcribe 2 Nano
Q4_K_M with word timestamps and no speaker labels. Compare within rows
because the recordings and runtimes differ. Linux uses a 22-second Clean
clip, Android uses four 30-second AMI excerpts and Apple uses six clips
totaling 56.52 seconds. The iPlay speeds use total audio divided by total
warm processing time. Pixel speeds use the median time per clip.

Vulkan and Tensor G5 results come from experimental builds. The Android
app uses CPU for meetings. Apple results come from optimized test libraries
and may differ from released apps.

### Linux · NVIDIA GeForce RTX 5060

| Clip | Style | First CPU | First GPU | Warm CPU | Warm GPU |
|---|---|---:|---:|---:|---:|
| 3 s | Clean | 99 ms | 7.65 s | 69.8 ms | **19.0 ms** |
| 3 s | Verbatim | 104 ms | 280 ms | 72.1 ms | **18.8 ms** |
| 22 s | Clean | 495 ms | 7.10 s | 430.7 ms | **78.2 ms** |
| 22 s | Verbatim | 531 ms | 369 ms | 465.1 ms | **79.1 ms** |

The [Linux Vulkan benchmark](https://github.com/codemyriad/zirmeto-inference/blob/40a321744fd6f3a46e4858be4ac7cbcfc88e5540/BENCHMARKS.md#experimental-linux-vulkan-on-a-physical-rtx-5060)
used four CPU threads and a public JFK sample, doubled for the 22-second
test. First times include model opening. Clean ran first for each length,
and Verbatim could reuse the driver cache. Warm times are medians of ten
more runs. Sustained speed uses the total audio and elapsed time across
those ten runs. Vulkan matched CPU text and word times on the tested clips.

### Android · Adreno 732 GPU

On the iPlay 70 mini Ultra, **CPU was about 3.8× faster** than the
[experimental Vulkan path](tools/android-vulkan/) across the four 30-second
clips. The GPU decoder requires 105 MiB of extra FP16 weights.

| AMI excerpts | CPU per clip | Vulkan per clip | Word agreement | Largest timestamp shift |
|---|---:|---:|---:|---:|
| 20 s · 2 clips | **1.16–1.25 s** | 4.50–4.95 s | 68/68 | 10 ms |
| 30 s · 4 clips | **1.75–1.94 s** | 6.64–7.40 s | 198/198 | 20 ms |

### GPU support

| GPU or runtime | Status |
|---|---|
| Apple GPUs | [Metal](patches/transcribe-metal.patch) measured on M4 and iPhone 16 |
| NVIDIA GeForce | Vulkan measured on RTX 5060. [Zirmeto NC’s separate CUDA runtime](https://github.com/codemyriad/gocassini/blob/2bcce7b43c35d07c6913df05dc70c125503f7e88/docs/exapp-install.md#L208) has no published timing here. |
| Qualcomm Adreno | Vulkan measured on Adreno 732 |
| Pixel 10 Pro · PowerVR DXT | Vulkan hit the output limit. The Pixel acceleration figures above use its TPU. |
| AMD Radeon | No verified Vulkan or HIP measurement |
| Intel Arc and integrated GPUs | No verified GPU measurement |

The default [shared runtime](inference.c#L78-L89) selects CPU and its
[build settings](cmake/Backend.cmake#L16-L18) disable Vulkan, HIP and CUDA.
The EPYC and Intel figures below measure CPU performance.

## Android meetings with speaker labels

**Ten minutes of meeting audio** took **1 min 11 s on the iPlay** and
**1 min 47 s on the Pixel**. These are measured times across two continuous
five-minute excerpts. The accelerator tests above cover transcription alone.

| Device · Android | EN2001a | ES2002a | Total | Speed |
|---|---:|---:|---:|---:|
| iPlay 70 mini Ultra · 14 | 35.4 s | 35.7 s | **71.1 s** | **8.4×** |
| Pixel 10 Pro · 17 | 51.8 s | 55.7 s | **107.5 s** | **5.6×** |

| Elapsed time by stage | Cohere | Speaker separation | Other work |
|---|---:|---:|---:|
| iPlay · Snapdragon 7+ Gen 3 | 35.2 s | 30.5 s | 5.4 s |
| Pixel · Tensor G5 | 52.6 s | 30.4 s | 24.5 s |

The [Android debug benchmark](https://github.com/codemyriad/zirmeto-android/blob/193707712327d38f62202f429625007d0a239168/docs/cohere-performance.md#continuous-meeting-speech-and-speakers)
uses minutes 3–8 of each [AMI meeting](https://groups.inf.ed.ac.uk/ami/corpus/).
It includes model opening, Silero speech detection, Cohere Clean with word
times, streaming Sortformer, speaker assignment and in-memory speaker
checkpoints. It excludes recording, voice matching, checkpoint disk writes
and export. Each device ran the pair once in the order shown. Stage times
are approximate. The app selected two speaker threads on the iPlay and four
on the Pixel. Both devices reported no thermal throttling at completion.

## Time for 10 minutes of audio

![Transcription speed in multiples of real time for phones, Macs and Linux servers. The table gives the figures for each device.](docs/device-throughput.svg)

At **10× real time**, one minute of processing covers ten minutes of audio.
Ranges show separate runs on the Pixel 8 and two hosts for EPYC Rome.

| Device | Processing | Speed | Estimated time |
|---|---|---:|---:|
| iPhone 16 | GPU · Metal | 28.3× | **21 s** |
| Galaxy S25 Ultra | CPU | 18.4× | **33 s** |
| Galaxy S24 Ultra | CPU | 16.3× | **37 s** |
| iPhone 16 | CPU fallback | 15.9× | **38 s** |
| Pixel 8 | CPU | 8.2–10.7× | **56 s–1 min 13 s** |
| Galaxy A15 5G | CPU | 5.0× | **2 min 01 s** |
| Galaxy S9+ | CPU | 2.7× | **3 min 43 s** |
| Apple M4 | GPU · Metal | 90.6× | **7 s** |
| Apple M4 | CPU | 43.0× | **14 s** |
| Mac mini · Intel i5-4308U | CPU · AVX2 | 8.1× | **1 min 14 s** |
| AMD EPYC Genoa | CPU · 4 threads | 29.0× | **21 s** |
| AMD EPYC Rome | CPU · 4 threads | 18.7–24.4× | **25–32 s** |
| Arm Neoverse N1 | CPU · 4 threads | 12.6× | **48 s** |
| Intel Xeon Skylake | CPU · 2 threads | 8.2× | **1 min 13 s** |

## Pixel 10 Pro · Tensor G5 TPU

The [experimental Android CLI](tools/tensor/) transcribes **30 seconds of
meeting audio in 0.83–0.85 seconds** with word timestamps. The TPU
runs the encoder and word-boundary head. A single prime CPU core decodes
the text and aligns the words. The Android app uses CPU for meetings.

| Pixel 10 Pro · Android 17 | 5 s clips · Verbatim | 30 s clips · Clean |
|---|---:|---:|
| CPU · 4 threads | 637–643 ms | 3.11–3.13 s |
| TPU encoder, CPU timing heads · 4 threads | 596–597 ms | 1.40–1.41 s |
| TPU encoder and boundary head, compact alignment · 4 threads | 494–538 ms | 1.53–1.62 s |
| TPU encoder and boundary head, compact alignment · 1 prime core | **294–296 ms** | **0.83–0.85 s** |

Ranges show warm median transcription times from two passes with reversed
mode order. Both tests used automatic language selection. They exclude
graph compilation and speaker labels. All TPU configurations agreed on
the text and timestamps in both tests.

- **30 seconds** · Four continuous AMI excerpts. All 198 words matched
  CPU after ignoring punctuation and case. Three words shifted by over
  80 ms, with a maximum shift of 410 ms.
- **5 seconds** · Eight 5-second AMI cuts and eight 5.11-second FLEURS
  clips. Twelve of 16 transcripts matched CPU exactly. Two differed in
  punctuation or capitalization. Wording differed on Indonesian and
  Russian, both outside Nano's supported language list.

**Startup** · The meeting graphs take about a minute to compile on the
Pixel. [Loading compiled graphs](tools/tensor/#startup-and-compiled-graphs)
takes **0.91–0.94 s** to initialize the TPU and transcribe the first
5.11-second clip after model loading. These graphs require 762 MiB of
storage in addition to the Nano model.

The Android debug app measures encoder replay separately at **110 ms**
per fixed 5.11-second input after warm-up.

<details>
<summary>What the numbers cover</summary>

Speed is audio duration divided by median processing time. The ten-minute
estimates assume that rate holds throughout a recording. Phone temperature
and server load can change sustained performance.

| Test | Audio | Runtime |
|---|---|---|
| Android phones in the ten-minute estimates | 15.84 s of Italian speech, Clean | Four CPU threads on physical phones, including JNI copies |
| iPhone 16 | Six clips totaling 56.52 s, Verbatim | iOS 18.6.2 on a physical phone, Metal by default or four CPU threads |
| Apple M4 | Six clips totaling 56.52 s | Metal or four CPU threads, engine call only |
| Intel Mac and Linux | FLEURS English and JFK, 21.56 s combined, Verbatim | Sum of the two clip medians, two threads on Intel and four on Arm and AMD |

The Intel Mac requires the [AVX2 runtime](README.md#intel-macs).

</details>

## Experimental Linux Vulkan on a physical RTX 5060

These are adapter measurements, separate from shipping CPU and Apple paths.
Linux x86-64, AMD Ryzen 5 7600, four decoding threads, ggml cascadelake CPU
module, GeForce RTX 5060 (8,151 MiB), NVIDIA 580.126.09, Vulkan 1.4.312.
The adapter reported `vulkan`, NVIDIA GeForce RTX 5060 and zero fallback.
Cohere placed 318 MiB of weights and scheduler buffers on Vulkan0. During
the benchmark `nvidia-smi dmon -s um` sampled up to 64% SM activity and
775 MiB total framebuffer use (226 MiB idle). Quantized pre-encoder
depthwise convolution still ran on CPU.

Each row starts a fresh process with automatic language and word times.
First transcript includes open plus first decode, excluding PCM file I/O.
Warm is the median of ten further calls. Speed divides total audio duration
by the sum of those ten decode times. Clean ran before Verbatim for each
length. Driver caches were left intact. The first Vulkan decode at each
shape was particularly expensive, so warm speed alone overstates the
benefit for short jobs.

| Actual backend | Audio | Style | Open ms | First transcript ms | Warm ms | Sustained speed |
|---|---:|---|---:|---:|---:|---:|
| CPU | 3 s | Clean | 22.9 | 98.8 | 69.8 | 43.0× |
| Vulkan | 3 s | Clean | 358.5 | 7654.6 | 19.0 | 112.2× |
| CPU | 3 s | Verbatim | 25.1 | 104.1 | 72.1 | 41.9× |
| Vulkan | 3 s | Verbatim | 239.3 | 279.9 | 18.8 | 149.7× |
| CPU | 22 s | Clean | 24.4 | 495.0 | 430.7 | 48.8× |
| Vulkan | 22 s | Clean | 242.9 | 7096.2 | 78.2 | 277.9× |
| CPU | 22 s | Verbatim | 26.1 | 531.4 | 465.1 | 47.5× |
| Vulkan | 22 s | Verbatim | 251.5 | 368.9 | 79.1 | 274.3× |

The [offline selector](README.md#experimental-linux-gpu-backends) subsequently
picked CPU for a phrase and Vulkan for ten windows with warm driver caches.
Direct CPU comparisons passed on 3, 11 and 22 seconds for both styles,
language, text, every word and millisecond boundary, cancellation and reuse.
With `VK_DRIVER_FILES=/nonexistent` a Vulkan request completed on CPU
with status 8 recorded as the fallback reason. Device loss and OOM were
simulated. These short public fixtures cannot establish general accuracy
or thermal stability on multi-hour recordings.

### Reproduce the comparison

Use the Vulkan build in the README and the pinned source's public JFK clip.
The [Nano Q4_K_M weights](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-Q4_K_M.gguf)
used here have SHA-256 `96685bb54510d43e6cd7c729d02931a232466721cc4de3cec5d5d4f3438bcf81`.

```sh
set -e
ffmpeg -i build/src/samples/jfk.wav -f f32le build/jfk
head -c 192000 build/jfk >build/short
cat build/jfk build/jfk >build/long
for backend in vulkan cpu; do
  for clip in short long; do
    for style in clean verbatim; do
      ZI_BENCH_BACKEND=$backend build/vk/zi-benchmark 4 10 "$style" build/model "build/$clip" \
        >"build/$backend-$clip-$style.jsonl"
    done
  done
done
for clip in short jfk long; do
  build/vk/zi-parity build/model "build/$clip" vulkan 4
done
```

Intel Arc and integrated GPUs, AMD Radeon Vulkan and HIP/ROCm, and
NVIDIA CUDA remain unqualified here. This host had no Intel or AMD GPU,
ROCm SDK or CUDA compiler. Keep these paths opt-in. The consumer work
in D-1673 through D-1677 and final comparison in D-1678 cover additional
devices, packaging and app-level validation.
