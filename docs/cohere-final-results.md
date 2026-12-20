# GNOME Cohere finalizer: review evidence

Paired local replays, Cohere Transcribe 2 Nano Q4_K_M, CPU, 3 inference threads. The scoring unit is a published word, not raw decoder text. The same 45-second 16 kHz audio, VAD and reference are used on both paths; NFKC, casefold, normalize curly apostrophes, remove other punctuation and micro-average word edit distance. All inputs were public; existing MAI 2.5 references were reused, with no new provider calls. No private meeting text or audio is in the fixtures.

| Corpus / reference | Clips | Reference words | Original WER | Broad 24 s join | Selective join (review profile) |
|---|---:|---:|---:|---:|---:|
| Previously studied AMI/ICSI, human | 48 | 5,909 | 18.77% | 18.31% | **18.19%** |
| Previously studied multilingual public meetings, MAI 2.5 | 34 | 3,562 | 12.80% | 12.24% | **12.24%** |
| New AMI/ICSI families, human | 24 | 3,081 | 16.46% | 16.75% | **16.33%** |
| Additional unused AMI/ICSI families, human | 13 | 2,013 | 18.18% | 17.69% | 18.33% |

**Decision:** D120 retired selective context. GNOME uses the original VAD spans and final-text labeling. On the 37 new meetings the selective rule saved only **one edit** (873 → 872). The paired 95% clip-bootstrap interval for WER change is **−0.33 to +0.33 percentage points** (10,000 resamples, seed 857). This is not a demonstrated general-purpose WER gain. Earliest 48 human clips were used during development; the 37 new clips are English, not a held-out Italian meeting claim. The 34 multilingual public excerpts include Italian, English and Spanish, but their references are machine-produced.

**Why selective rather than broad?** It retains the public-set gain with 33 joined decodes rather than 53. Across all 119 clips it asks for **170 rather than 221** new context windows; only one selective candidate was rejected. With a complete live cache, original spans are normally free at Stop, so even these 170 are incremental work. Without a live cache the finalizer decodes accepted joined spans **instead of** the component spans, not in addition. Compute counts are not elapsed-time guarantees on mobile hardware.

**Cold elapsed time:** a separate paired run of the two profiles under review on the 37 new meetings (27.75 audio minutes), no live cache, took **81.7 s standard vs 80.9 s selective** on this Linux workstation. Both timings include per-clip VAD, recognition and text labeling but exclude model loading. Reproduced 873 vs 872 edits. This is a local observation, not a mobile or warm-cache speed claim.

**Language:** replaying the shipped block/abstention policy on 282 held-out FLEURS and multilingual meeting auto transcripts gave 278 correct labels, three abstentions and zero incorrect among the 281 with at least four tokens; the other clip was too short. This is text language, not verification that the speaker used only one language. The new reader is intentionally narrower than a general fastText runtime and the block policy is not the earlier whole-clip experiment.

**Reproduction of the historical comparison:** The paired replay script and both implementations are available at [zirmeto-gnome@bbdac703](https://github.com/codemyriad/zirmeto-gnome/tree/bbdac7031e07e80a40e884b4dbde1ebe6432e764/tools/cohere-final). See the [GNOME finalizer notes](cohere-final.md) to preview the current profile.

## Matched Whistle comparison and Linux package delivery (D-1662 / D-1667)

The D120 finalizer policy above (original VAD spans and final-text labeling, `cohere-vad-final-v1`) is preserved unchanged. On Linux packages (Flatpak, `.deb`, `.rpm`, Arch), Whistle weights (`whistle.cact`) and the Cactus Needle runtime (`libneedle3.so`, `cactus_needle`) are retired in favor of a one-time, user-consented download of **Cohere Transcribe 2 Nano Q4_K_M** stored outside the package under `$XDG_DATA_HOME/zirmeto/models/` (reused across package updates with zero model bytes transferred).

| Dimension | Retired Whistle (`whistle.cact` + Needle) | Recommended Cohere Transcribe 2 Nano Q4_K_M (`cohere-transcribe-2-nano-q4km-v1`) | Optional Parakeet Ultra int8 v2 (`parakeet-ultra-0.6b-int8-v2`) |
|---|---|---|---|
| Bundled in Linux packages | Previously bundled in `/usr/share/zirmeto/whistle` (retired) | **Never bundled** — downloaded once with explicit user consent | **Never bundled** — optional explicit consent download |
| Compressed download size | N/A (retired from packages) | 297,453,684 bytes (~298 MB; ~390 MB with Nemotron + CAM++) | 465,446,146 bytes (~466 MB) |
| Installed disk size | N/A (retired) | 334,728,224 bytes (~335 MB) | 671,608,018 bytes (~672 MB) |
| Storage location & update reuse | Replaced on every package update | `$XDG_DATA_HOME/zirmeto/models/` (persists across Flatpak/deb/rpm/Arch updates) | `$XDG_DATA_HOME/zirmeto/models/` (persists across updates) |
| Languages | English-focused legacy baseline | 14 languages (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh) | 25 European languages (+16 additional over Cohere; no automatic routing) |
| Transcript style | Fixed output | Clean & Verbatim (`cohere-vad-final-v1`) | Fixed output |
| Isolated worker & VAD | Shared Silero VAD v6.3 + private Python ORT | Preserved: `cohere_worker.py` + `transcribe.cpp` + shared Silero VAD v6.3 | Preserved: `parakeet_worker.py` + `sherpa-onnx` + shared Silero VAD v6.3 |
| Historical transcripts | Readable with `details.model.whistle` provenance | Full provenance preserved (`cohere-transcribe-2-nano-q4km-v1@...`) | Full provenance preserved (`parakeet-ultra-0.6b-int8-v2@...`) |
