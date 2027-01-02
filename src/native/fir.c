/* SPDX-License-Identifier: GPL-3.0-or-later
 * D11.2. Preserve the order of the 97 binary64 multiplies and adds, including
 * at the ends of the recording. Only different output positions are independent.
 */
#include <stddef.h>

enum { BLOCK = 256, RADIUS = 48, TAPS = 2 * RADIUS + 1 };

void zirmeto_fir_48k_16k_v1(const float *pcm, size_t frames, size_t center,
                           const float taps[TAPS], float *output, size_t count) {
    for (size_t first = 0; first < count; first += BLOCK) {
        size_t length = count - first < BLOCK ? count - first : BLOCK;
        /* The first output needs 48 frames on either side of center. Widen
         * this block and its context once, padding only outside the input. */
        double input[3 * BLOCK + 2 * RADIUS];
        for (size_t i = 0; i < 3 * (length - 1) + TAPS; ++i) {
            size_t position = center + 3 * first + i;
            input[i] = position >= RADIUS && position - RADIUS < frames
                ? pcm[position - RADIUS] : 0.0;
        }
        double sums[BLOCK] = {0};
        for (size_t tap = 0; tap < TAPS; ++tap) {
            const double *samples = input + 2 * RADIUS - tap;
            const double scale = taps[tap];
            for (size_t i = 0; i < length; ++i)
                sums[i] += scale * samples[3 * i];
        }
        for (size_t i = 0; i < length; ++i)
            output[first + i] = (float)sums[i];
    }
}
