// Research driver for the Nano test graphs. One process, one model.
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>

namespace {
// One model per process. Buffer sizes are checked against the loaded graphs.
const int window = std::getenv("ZIRMETO_LONG_WINDOW") ? 384 : 64;
const int steps = window * 8;
// The 384-frame graph fuses the projection into the final block.
const int last = window == 384 ? 24 : 25;

#define CHECK(call) do { auto status = (call); if (status != kLiteRtStatusOk) { \
    fprintf(stderr, "LiteRT %s failed %d\n", #call, int(status)); return false; } } while (0)

struct Stage {
    LiteRtModel model{};
    LiteRtCompiledModel compiled{};
    LiteRtTensorBuffer input{}, output{}, mask{};

    ~Stage() {
        if (mask) LiteRtDestroyTensorBuffer(mask);
        if (input) LiteRtDestroyTensorBuffer(input);
        if (output) LiteRtDestroyTensorBuffer(output);
        if (compiled) LiteRtDestroyCompiledModel(compiled);
        if (model) LiteRtDestroyModel(model);
    }

    bool buffer(LiteRtEnvironment env, bool in, int rows, int cols, int index = 0,
                bool borrowed = false) {
        LiteRtSignature signature;
        LiteRtTensor tensor;
        LiteRtRankedTensorType type;
        LiteRtTensorBufferRequirements req;
        CHECK(LiteRtGetModelSignature(model, 0, &signature));
        auto get = in ? LiteRtGetSignatureInputTensorByIndex : LiteRtGetSignatureOutputTensorByIndex;
        auto requirements = in ? LiteRtGetCompiledModelInputBufferRequirements :
                                 LiteRtGetCompiledModelOutputBufferRequirements;
        CHECK(get(signature, index, &tensor));
        CHECK(LiteRtGetRankedTensorType(tensor, &type));
        if (type.element_type != kLiteRtElementTypeFloat32 ||
            type.layout.rank != (cols ? 2 : 1) || type.layout.dimensions[0] != rows ||
            (cols && type.layout.dimensions[1] != cols)) return false;
        // The next stage owns each intermediate buffer. Check the producer
        // signature without allocating another copy of its output.
        if (borrowed) return true;
        const size_t count = size_t(rows) * (cols ? cols : 1);
        CHECK(requirements(compiled, 0, index, &req));
        auto &buf = index ? mask : (in ? input : output);
        CHECK(LiteRtCreateManagedTensorBufferFromRequirements(env, &type, req, &buf));
        size_t bytes;
        CHECK(LiteRtGetTensorBufferPackedSize(buf, &bytes));
        return bytes == count * sizeof(float);
    }

    bool init(LiteRtEnvironment env, LiteRtOptions options, const char* file, int i) {
        CHECK(LiteRtCreateModelFromFile(env, file, &model));
        CHECK(LiteRtCreateCompiledModel(env, model, options, &compiled));
        bool delegated = false;
        CHECK(LiteRtCompiledModelIsNonCpuFullyAccelerated(compiled, &delegated));
        LiteRtSignature signature;
        LiteRtParamIndex n;
        CHECK(LiteRtGetModelSignature(model, 0, &signature));
        CHECK(LiteRtGetNumSignatureInputs(signature, &n));
        if (!delegated) return false;
        if (i == 26) {
            return n == 3 && buffer(env, true, window, 768, 0, true) &&
                   buffer(env, true, steps, 128, 1, true) &&
                   buffer(env, true, steps, 1, 2) && buffer(env, false, steps, 2);
        }
        if (i == 25) {
            if (n != 1) return false;
        } else if (n != 2 || !buffer(env, true, i == 0 ? window * 7 : window, 0, 1)) {
            return false;
        }
        return buffer(env, true, i == 0 ? steps : window, i == 0 ? 128 : 768) &&
               buffer(env, false, window, i == last ? 1024 : 768, 0, i != last);
    }
};

struct Runtime {
    LiteRtEnvironment env{};
    LiteRtOptions options{};
    ~Runtime() {
        if (options) LiteRtDestroyOptions(options);
        if (env) LiteRtDestroyEnvironment(env);
    }
};

struct Encoder : Runtime {
    Stage stages[26], timing;

    bool setup(const char* root) {
        LiteRtEnvOption dirs[3]{};
        dirs[0].tag = kLiteRtEnvOptionTagDispatchLibraryDir;
        dirs[1].tag = kLiteRtEnvOptionTagCompilerPluginLibraryDir;
        dirs[2].tag = kLiteRtEnvOptionTagCompilerCacheDir;
        for (auto &dir : dirs) {
            dir.value.type = kLiteRtAnyTypeString;
            dir.value.str_value = root;
        }
        // Precompiled mode supplies only the dispatch library directory.
        CHECK(LiteRtCreateEnvironment(std::getenv("ZIRMETO_PRECOMPILED") ? 1 : 3, dirs, &env));
        CHECK(LiteRtCreateOptions(&options));
        CHECK(LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorNpu));
        for (int i = 0; i <= last; ++i) {
            std::string name = i == 0 ? "pre" : i == 25 ? "final" : std::to_string(i-1);
            std::string path = std::string(root) + "/" + name + ".tflite";
            if (!stages[i].init(env, options, path.c_str(), i)) {
                fprintf(stderr, "TPU stage %s unavailable\n", name.c_str());
                return false;
            }
        }
        if (std::getenv("ZIRMETO_COMPACT") &&
            !timing.init(env, options, (std::string(root) + "/boundary.tflite").c_str(), 26)) {
            fprintf(stderr, "TPU boundary unavailable\n");
            return false;
        }
        fprintf(stderr, "TPU ready, %d stages, boundary=%s\n", last + 1, timing.compiled ? "TPU" : "CPU");
        return true;
    }

    bool run(const float* mel, float* out, int frames = steps,
             int ctc_layer = -1, float* ctc = nullptr, int wbh_layer = -1, float* boundary = nullptr) {
        if (frames < 3 || frames > steps || (frames != steps && !stages[0].mask)) return false;
        const int valid = (frames - 1 + 7) / 8;
        if (ctc && (ctc_layer < 0 || ctc_layer >= last - 1)) return false;
        if (boundary && (wbh_layer < 0 || wbh_layer >= last - 1)) return false;
        if (!load_mel(mel, frames)) return false;
        void* addr;
        for (int i = 0; i <= last; ++i) {
            Stage& stage = stages[i];
            auto& target = i == last ? stage.output : stages[i+1].input;
            if (stage.mask) {
                CHECK(LiteRtLockTensorBuffer(stage.mask, &addr, kLiteRtTensorBufferLockModeWrite));
                auto* mask = static_cast<float*>(addr);
                if (i == 0) {
                    // One concatenated mask for the stride-2, -4 and -8 convolutions.
                    for (int stride : {2, 4, 8}) {
                        for (int j = 0; j < steps / stride; ++j) *mask++ = j * stride < frames - 1 ? 1.f : 0.f;
                    }
                } else {
                    for (int j = 0; j < window; ++j) mask[j] = j < valid ? 1.f : 0.f;
                }
                CHECK(LiteRtUnlockTensorBuffer(stage.mask));
            } else if (valid < window && i > 0 && i < 25) {
                return false;
            }
            LiteRtTensorBuffer inputs[] = {stage.input, stage.mask};
            CHECK(LiteRtRunCompiledModel(stage.compiled, 0, stage.mask ? 2 : 1, inputs, 1, &target));
            const bool read_ctc = ctc && i == ctc_layer + 1;
            const bool read_boundary = boundary && i == wbh_layer + 1;
            // The boundary graph consumes existing LiteRT buffers directly.
            if (read_boundary && timing.compiled) {
                CHECK(LiteRtLockTensorBuffer(timing.mask, &addr, kLiteRtTensorBufferLockModeWrite));
                for (int j = 0; j < steps; ++j) static_cast<float*>(addr)[j] = j < frames - 1 ? 1.f : 0.f;
                CHECK(LiteRtUnlockTensorBuffer(timing.mask));
                LiteRtTensorBuffer args[] = {target, stages[0].input, timing.mask};
                CHECK(LiteRtRunCompiledModel(timing.compiled, 0, 3, args, 1, &timing.output));
                CHECK(LiteRtLockTensorBuffer(timing.output, &addr, kLiteRtTensorBufferLockModeRead));
                memcpy(boundary, addr, steps*2*sizeof(float));
                CHECK(LiteRtUnlockTensorBuffer(timing.output));
            }
            if (read_ctc || (read_boundary && !timing.compiled)) {
                CHECK(LiteRtLockTensorBuffer(target, &addr, kLiteRtTensorBufferLockModeRead));
                if (read_ctc) memcpy(ctc, addr, window*768*sizeof(float));
                if (read_boundary && !timing.compiled) memcpy(boundary, addr, window*768*sizeof(float));
                CHECK(LiteRtUnlockTensorBuffer(target));
            }
        }

        CHECK(LiteRtLockTensorBuffer(stages[last].output, &addr, kLiteRtTensorBufferLockModeRead));
        memcpy(out, addr, window*1024*sizeof(float));
        CHECK(LiteRtUnlockTensorBuffer(stages[last].output));
        if (ctc) for (int i = 0; i < window*768; ++i) if (!std::isfinite(ctc[i])) return false;
        const int boundary_size = timing.compiled ? steps*2 : window*768;
        if (boundary) for (int i = 0; i < boundary_size; ++i) if (!std::isfinite(boundary[i])) return false;
        for (int i = 0; i < window*1024; ++i) if (!std::isfinite(out[i])) return false;
        return true;
    }
    bool load_mel(const float* mel, int frames) {
        void* addr;
        CHECK(LiteRtLockTensorBuffer(stages[0].input, &addr, kLiteRtTensorBufferLockModeWrite));
        for (int t = 0; t < steps; ++t)
            for (int f = 0; f < 128; ++f)
                static_cast<float*>(addr)[t*128+f] = t < frames ? mel[f*frames+t] : 0.f;
        CHECK(LiteRtUnlockTensorBuffer(stages[0].input));
        return true;
    }
};
}  // namespace

extern "C" bool pixel_encode_timed(const char* root, const float* input, int frames, float* out,
                                    int ctc_layer, float* ctc, int wbh_layer, float* boundary) {
    static std::mutex lock;
    std::lock_guard<std::mutex> guard(lock);
    static Encoder encoder;
    static const bool ready = encoder.setup(root);
    return ready && encoder.run(input, out, frames, ctc_layer, ctc, wbh_layer, boundary);
}
