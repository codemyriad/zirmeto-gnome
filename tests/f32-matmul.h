// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "ggml-cpu.h"
#include <string.h>

// The odd row count forces ggml's vector-dot fallback in reference mode.
// Include a partial row block, both possible frame tails and a strided view.
static bool check_f32_rows(ggml_backend_t cpu, void (*reference)(ggml_backend_t, bool)) {
    const int shapes[][4] = {
        {768, 257, 3, 0}, {768, 273, 7, 0}, {1280, 511, 8, 0}, {1280, 259, 9, 8},
    };
    uint32_t state = 17;
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
        const int k = shapes[s][0], rows = shapes[s][1], frames = shapes[s][2], pad = shapes[s][3];
        struct ggml_init_params params = {4u << 20, NULL, false};
        struct ggml_context *ctx = ggml_init(params);
        struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
        struct ggml_tensor *storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k + pad, frames);
        struct ggml_tensor *y = ggml_view_2d(ctx, storage, k, frames, storage->nb[1], 0);
        struct ggml_tensor *inputs[] = {x, storage};
        for (int t = 0; t < 2; ++t) {
            for (int64_t i = 0; i < ggml_nelements(inputs[t]); ++i) {
                state = state * 1664525u + 1013904223u;
                ((float *)inputs[t]->data)[i] = (float)(state >> 8) * 0x1p-23f - 1.0f;
            }
        }
        struct ggml_tensor *product = ggml_mul_mat(ctx, x, y);
        struct ggml_tensor *expected = ggml_dup_tensor(ctx, product);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, product);
        reference(cpu, true);
        bool ok = ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS;
        reference(cpu, false);
        const size_t size = ggml_nbytes(product);
        memcpy(expected->data, product->data, size);
        memset(product->data, 0, size);
        ok = ok && ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS &&
             memcmp(expected->data, product->data, size) == 0;
        ggml_free(ctx);
        if (!ok) return false;
    }
    return true;
}
