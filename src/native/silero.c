/* SPDX-License-Identifier: GPL-3.0-or-later
 * The detector owns the four binary64 values across frames. No retained audio. */
#include <stddef.h>

void zirmeto_silero_high_pass(const float *pcm, size_t count, double state[4], float *filtered) {
    double x1 = state[0], x2 = state[1], y1 = state[2], y2 = state[3];
    for (size_t i = 0; i < count; ++i) {
        const double x = pcm[i];
        double y = 0.9726138984998437 * x
                 + -1.9452277969996874 * x1
                 + 0.9726138984998437 * x2
                 - -1.9444776577670935 * y1
                 - 0.9459779362322813 * y2;
        if (-1e-25 < y && y < 1e-25) y = 0.0;
        x2 = x1;
        x1 = x;
        y2 = y1;
        y1 = y;
        filtered[i] = (float)y;
    }
    state[0] = x1;
    state[1] = x2;
    state[2] = y1;
    state[3] = y2;
}
