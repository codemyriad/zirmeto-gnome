Speech model weights are not bundled in Zirmeto packages (D-1662 / D-1667).
Whistle weights and the Cactus Needle engine have been retired.
Recommended Cohere Transcribe 2 Nano Q4_K_M weights (Apache-2.0; upstream
https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano, quantized GGUF
https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/tree/e964315c3683c5c767418452ccce0819f455ac11)
and optional Parakeet Ultra, Nemotron diarization and CAM++ weights are
downloaded once with explicit user consent into persistent per-user storage
outside the package and reused across updates. See LICENSE-Apache-2.0.txt.

JFK audio/reference: public-domain US federal government material (1961
inaugural address), supplied through the shared Zirmeto coordination fixtures.

Silero VAD v6.3, snakers4/silero-vad revision
63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01, is MIT-licensed.
Its pinned model is bundled at build time; see LICENSE-Silero-MIT.txt.

ONNX Runtime 1.31.0 (Microsoft, MIT), which runs Silero VAD, is the pinned
upstream PyPI wheel for the package's Python (URLs and sha256 in pins.json),
installed unpacked in the app's private directory without its model tools
or C API library; see LICENSE-ONNXRuntime-MIT.txt, and
onnxruntime/ThirdPartyNotices.txt there for the third-party components it
includes.
