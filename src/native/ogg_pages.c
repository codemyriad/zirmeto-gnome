/* SPDX-License-Identifier: GPL-3.0-or-later
 * The ordinary middle pages in some phone recordings hold one short packet
 * apiece. Return a verified prefix. Leave the first unhandled page, including
 * any error, to the full reader. No allocation, I/O or retained pointers. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static uint32_t little32(const unsigned char *p) {
    return p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* Ogg uses the non-reflected order, with no final XOR. Read the next
 * four bytes in that order, including on unaligned addresses. */
static uint32_t big32(const unsigned char *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}

static uint32_t four(uint32_t value, uint32_t table[][256]) {
    return table[3][value >> 24] ^ table[2][(value >> 16) & 255] ^
           table[1][(value >> 8) & 255] ^ table[0][value & 255];
}

static uint32_t page_crc(const unsigned char *page, size_t length, uint32_t table[8][256]) {
    /* The caller has checked that the page has one lace and at least 29 bytes.
     * Process its 28-byte header and lace with the stored CRC (22..25) zeroed. */
    uint32_t sum = 0;
    for (size_t i = 0; i < 16; i += 8)
        sum = four(sum ^ big32(page + i), table + 4) ^ four(big32(page + i + 4), table);
    sum = four(sum ^ big32(page + 16), table);
    sum = four(sum ^ (big32(page + 20) & UINT32_C(0xffff0000)), table);
    sum = four(sum ^ (big32(page + 24) & UINT32_C(0x0000ffff)), table);

    size_t i = 28;
    for (; i + 8 <= length; i += 8)
        sum = four(sum ^ big32(page + i), table + 4) ^ four(big32(page + i + 4), table);
    for (; i < length; ++i)
        sum = (sum << 8) ^ table[0][(sum >> 24) ^ page[i]];
    return sum;
}

/* A single nonempty lace below 255 encodes the whole packet. */
static void short_packet(unsigned char *out, const unsigned char *data, size_t size) {
    out[0] = 'A';
    out[1] = (unsigned char)size;
    memset(out + 2, 0, 7);
    memcpy(out + 9, data, size);
}

/* durations is the reader's 256-entry TOC table. Zero means to ask the
 * full parser. totals receives output bytes, pages (= packets) and samples. */
size_t zirmeto_packet_pages_v1(const unsigned char *src, size_t length,
                               uint32_t serial, uint32_t seq, const uint16_t durations[256],
                               unsigned char *out, size_t capacity, size_t totals[3]) {
    if (!src || !durations || !out || !totals || length > 65536) return 0;
    /* Row zero is the usual Ogg CRC byte table. Each following row
     * includes one more zero byte, for a byte further back in a word. */
    uint32_t table[8][256];
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t v = i << 24;
        for (int j = 0; j < 8; ++j)
            v = (v << 1) ^ ((v >> 31) ? UINT32_C(0x04c11db7) : 0);
        table[0][i] = v;
    }
    for (size_t j = 1; j < 8; ++j) {
        for (size_t i = 0; i < 256; ++i) {
            uint32_t v = table[j - 1][i];
            table[j][i] = (v << 8) ^ table[0][v >> 24];
        }
    }
    size_t read = 0, written = 0, pages = 0, samples = 0;
    while (length - read >= 29 && seq != UINT32_MAX) {
        const unsigned char *p = src + read;
        /* Magic, version 0 and no flags (especially no continuation or EOS). */
        if (memcmp(p, "OggS\0\0", 6) || little32(p + 14) != serial ||
            little32(p + 18) != seq || p[26] != 1) break;
        size_t size = p[27];
        if (size == 0 || size == 255 || 28 + size > length - read ||
            9 + size > capacity - written || !durations[p[28]]) break;
        if (page_crc(p, 28 + size, table) != little32(p + 22)) break;
        /* exact-opus-audio-v1 uses A, the uint64 little-endian length and the packet. */
        short_packet(out + written, p + 28, size);
        written += 9 + size;
        samples += durations[p[28]];
        pages++;
        seq++;
        read += 28 + size;
    }
    totals[0] = written;
    totals[1] = pages;
    totals[2] = samples;
    return read;
}

/* One already verified page containing many whole packets. Leave continuations,
 * empty packets and durations that need more than the first byte to the reader.
 * Return the number of samples, or zero to ignore the output and use Python. */
size_t zirmeto_packet_group_v1(const unsigned char *sizes, size_t count,
                               const unsigned char *payload, size_t length,
                               const uint16_t durations[256], unsigned char *out, size_t capacity) {
    if (!sizes || !payload || !durations || !out || count > 255 ||
        length > 254 * count || capacity < length + 9 * count) return 0;
    size_t read = 0, written = 0, samples = 0;
    for (size_t i = 0; i < count; ++i) {
        size_t size = sizes[i];
        if (!size || size == 255 || size > length - read) return 0;
        uint16_t duration = durations[payload[read]];
        if (!duration) return 0;
        short_packet(out + written, payload + read, size);
        read += size;
        written += 9 + size;
        samples += duration;
    }
    return read == length ? samples : 0;
}
