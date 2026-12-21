// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "ggml-cpu.h"
#include <math.h>
#include <string.h>

// Use half-representable weights so the generic F16 path computes the
// same products as the specialized F32 path, including at padded edges.
static bool depthwise_equal(ggml_backend_t cpu, int width, int height) {
    const int channels = 7;
    struct ggml_init_params params = {16u << 20, NULL, false};
    struct ggml_context *ctx = ggml_init(params);
    struct ggml_tensor *src = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, height, channels, 2);
    struct ggml_tensor *w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, 1, channels);
    struct ggml_tensor *half = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 1, channels);
    uint32_t state = 17;
    struct ggml_tensor *inputs[] = {src, w};
    for (int t = 0; t < 2; ++t) {
        for (int64_t i = 0; i < ggml_nelements(inputs[t]); ++i) {
            state = state * 1664525u + 1013904223u;
            ((float *)inputs[t]->data)[i] = (float)(state >> 8) * 0x1p-23f - 1.0f;
        }
    }
    ggml_fp32_to_fp16_row((float *)w->data, (ggml_fp16_t *)half->data, ggml_nelements(w));
    ggml_fp16_to_fp32_row((ggml_fp16_t *)half->data, (float *)w->data, ggml_nelements(w));

    struct ggml_tensor *ref = ggml_conv_2d_dw_direct(ctx, half, src, 2, 2, 1, 1, 1, 1);
    struct ggml_tensor *result = ggml_conv_2d_dw_direct(ctx, w, src, 2, 2, 1, 1, 1, 1);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, ref);
    ggml_build_forward_expand(graph, result);
    bool ok = ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS;
    // Differently-vectorized loops (zi_depthwise vs generic F16 reference) can
    // contract different FMA subsets (e.g. GCC 16 SLP epilogue), so allow tight FMA tolerance.
    const float *a = (const float *)ref->data;
    const float *b = (const float *)result->data;
    for (int64_t i = 0; ok && i < ggml_nelements(result); ++i) {
        ok = isfinite(a[i]) && isfinite(b[i]) && fabsf(a[i] - b[i]) <= 1e-5f * (1.0f + fabsf(a[i]));
    }
    ggml_free(ctx);
    return ok;
}

static bool check_depthwise(ggml_backend_t cpu) {
    const int heights[] = {1, 37, 128};
    for (int i = 0; i < 3; ++i) {
        if (!depthwise_equal(cpu, 32, heights[i]) || !depthwise_equal(cpu, 64, heights[i])) return false;
    }
    return true;
}

// A batch of two takes ggml's generic path. Compare the first item
// with the single-item path, including asymmetric worker partitions.
static bool im2col_equal(ggml_backend_t cpu, int width, int dilation) {
    const bool spatial = dilation == 0;
    const int channels = 17;
    struct ggml_init_params params = {2u << 20, NULL, false};
    struct ggml_context *ctx = ggml_init(params);
    struct ggml_tensor *kernel = spatial ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, channels, 1)
                                         : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, channels, 1);
    struct ggml_tensor *packed[2];
    for (int batch = 1; batch <= 2; ++batch) {
        struct ggml_tensor *src = spatial ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, 7, channels, batch)
                                          : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, channels, batch);
        for (int64_t i = 0; i < ggml_nelements(src); ++i) ((float *)src->data)[i] = (float)(i + 1);
        packed[batch-1] = ggml_im2col(ctx, kernel, src, 1, spatial, 2 * dilation, 0,
                                     spatial ? 1 : dilation, spatial, spatial, GGML_TYPE_F32);
    }
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, packed[0]);
    ggml_build_forward_expand(graph, packed[1]);
    bool ok = ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS &&
              memcmp(packed[0]->data, packed[1]->data, ggml_nbytes(packed[0])) == 0;
    ggml_free(ctx);
    return ok;
}

static bool check_im2col(ggml_backend_t cpu) {
    return im2col_equal(cpu, 32, 0) && im2col_equal(cpu, 511, 1) &&
           im2col_equal(cpu, 73, 8) && im2col_equal(cpu, 3, 4);
}
