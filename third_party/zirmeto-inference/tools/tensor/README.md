# Pixel 10 Pro word timing

Standalone research CLI for the Tensor G5 and Zirmeto's Nano Q4_K_M.
The Android app and shared runtime do not load these graphs.

| Mode | Encoder | Word boundary | CTC projection |
|---|---|---|---|
| CPU | CPU | CPU | All 14,965 classes |
| Dense | TPU | CPU | All 14,965 classes |
| Compact | TPU | TPU | CPU, transcript labels and blank |
| Prime | TPU | TPU | Same compact alignment on the prime core |

The compact timing graph consumes the original mel buffer and block 18
directly on the TPU. Scaling before variance reduction limits half-precision
overflow. The short and meeting graphs return 4 and 24 KiB of boundary
scores respectively. Block 8 supplies 192 KiB or 1,152 KiB of states
for CTC. Selecting rows after decoding works
because every admissible alignment visits every frame once. The softmax
normalization changes by the same amount for every path. The path can
still differ at floating-point ties, and compact scores cannot be used as
full-vocabulary confidence estimates.

The encoder uses valid-frame masks at each convolution stride, attention
and depthwise convolution. The selected graphs accept up to 512 or 3,072
mel frames. Longer inputs, internal long-form mode and tensor dumps use CPU. Do not concatenate independent windows to
simulate full-context inference. The test requires full TPU delegation.
A failed compilation or nonfinite output fails the run.

### Continuous 30-second excerpts

The 384-frame encoder fuses the decoder projection into its last block.
Every attention layer sees the whole input. The boundary graph splits
the temporal axis into two equal parts to keep intermediate tensors small.
It computes a shared mean and variance across both halves, masks padding
and adds two dilation lengths of context at each convolution seam.
The final scores are concatenated in time order. The NumPy test uses
an unsplit, unpadded reference.

## Reproduce

Use a disposable Linux x86-64 directory, Python 3.11, CMake, Ninja, ffmpeg,
adb and NDK 28.2.13676358. Set TOOLS to this directory, GGUF to the pinned
model, SERIAL to the Pixel and TC to a fresh transcribe.cpp checkout at
fcdf11ce393741db1bf7a84c9d3b6d74c6684866 with ggml 1.1.0.
Extract android_arm64 and litert_cc_sdk from the [LiteRT 2.5.0 archive](https://storage.googleapis.com/litert/binaries/2.5.0/litert_prebuilts.zip)
into the working directory. Keep graphs, weights and logs outside the repo.
Logs contain transcripts. The script removes its temporary device directory.

```bash
python -m pip install ai-edge-litert==2.5.0 gguf==0.19.0 numpy==2.4.6 flatbuffers==26.12.11
patch --fuzz=0 -p1 -d "$TC" < "$TOOLS/pixel.patch"
python "$TOOLS/test_masks.py" "$GGUF"
python "$TOOLS/test_boundary.py" "$GGUF"
bash "$TOOLS/benchmark.sh" "$SERIAL" "$TC" "$GGUF"
```

The default run tests eight variable-length FLEURS inputs after warming up
on JFK. For the meeting comparison, set MEETINGS to a directory with
EN2001a.f32 and ES2002a.f32 (20 seconds each from 03:00 of AMI,
16 kHz mono float32 little-endian). Each yields four independent 5-second
clips. This mode also runs eight 5.11-second FLEURS cuts. Indonesian and
Russian test unsupported languages. The CLI uses automatic language
selection and verbatim style. The prime mode uses one thread on CPU 7.
All other modes use four threads on cores 2–5. These masks are specific
to the Pixel 10 Pro. CPU-only runs on the prime core took 1.23 s per
clip, so the single-thread setting is confined to the TPU test. The script reverses
mode order for the second pass. Timings sum mel, encode and decode
(including alignment) after one warm-up per mode. Initial graph compilation
can take tens of seconds. The performance figures exclude diarization.


Set `LONG_MEETINGS` to a directory with `EN2001a.pcm` and `ES2002a.pcm`
for the 30-second test. Each file should start at minute 3 of the AMI
meeting and contain at least one minute of 16 kHz mono signed little-endian
PCM16. This mode takes two 30-second clips per meeting and selects Clean
style. It takes precedence over MEETINGS. Use a separate working directory
for each graph size. A 384-frame graph also runs shorter clips but pays
for the whole window.

## Startup and compiled graphs

Set `REPLAY=1` to test direct loading on the same Pixel. After measuring
the normal modes, the script collects only the compiled stages from this
run, then starts two new CLI processes with just the dispatch directory
configured. The replay check requires full TPU delegation and identical
transcripts and timed words, including the first clip. It removes the
temporary copies with the rest of the benchmark. This is a local test
of LiteRT 2.5.0 cache files, with no cross-device compatibility guarantee.

| Tensor G5 graph set | Compiled graphs | First 5.11 s input | Warm meeting or short clips |
|---|---:|---:|---:|
| Short | 724 MiB | 850–866 ms | 287–294 ms |
| Meeting | 762 MiB | 908–940 ms | 802–806 ms |

Both first inputs used JFK. The meeting test then ran four 30-second
excerpts and the short test ran sixteen clips around five seconds each.
These are new-process timings on a warm filesystem. They include TPU
initialization in the encoder time and exclude GGUF loading. Graph
compilation is separate and took about a minute for the meeting graphs
on this phone. The original GGUF is still needed for CPU decoding.

Each intermediate activation goes directly into the next stage's input
buffer. Checking its shape without allocating a second output removes
24 redundant buffer requests of 384 × 768 float32 values each in meeting
mode (27 MiB of requested storage). Actual resident memory depends on
the driver.
