// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "ggml-cpu.h"
#include "ggml-quants.h"
#include <string.h>

// Use a cast node so that the selected CPU module supplies the converter.
// Compare all bytes including the scale and the 16-value sums.
static bool check_q8_k(ggml_backend_t cpu) {
    enum { width = 3 * QK_K, rows = 1024 };
    struct ggml_init_params params = {8u << 20, NULL, false};
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    struct ggml_tensor * result = ggml_cast(ctx, src, GGML_TYPE_Q8_K);
    struct ggml_tensor * expected = ggml_dup_tensor(ctx, result);
    float * x = (float *)src->data;
    uint32_t state = 17;
    for (int i = 0; i < width * rows; ++i) {
        state = state * 1664525u + 1013904223u;
        x[i] = (float)(state >> 8) * 0x1p-23f - 1.0f;
    }
    for (int j = 0; j < QK_K; ++j) {
        x[j] = j % 2 ? -0.0f : 0.0f;
        x[QK_K + j] = j % 2 ? -1.0f : 1.0f;
        x[2 * QK_K + j] = -x[QK_K + j];
        x[3 * QK_K + j] = (float)(j % 254) - 126.5f;
        x[4 * QK_K + j] = (float)(j + 1);
        x[5 * QK_K + j] = -x[4 * QK_K + j];
    }
    x[3 * QK_K] = -127.0f; // unit scale, exact half-integer rounding cases
    memset(expected->data, 0x55, ggml_nbytes(expected));
    memset(result->data, 0xaa, ggml_nbytes(result));
    quantize_row_q8_K_ref(x, (block_q8_K *)expected->data, width * rows);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    bool ok = ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS &&
              memcmp(expected->data, result->data, ggml_nbytes(result)) == 0;
    ggml_free(ctx);
    return ok;
}
