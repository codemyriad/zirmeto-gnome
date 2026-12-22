// Exercise the Android pair's ownership and failure handling on Linux.
// Only the GPU-facing runtime calls are replaced. No model or driver is used.
#include "inference.h"
#include <transcribe.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static int init_calls, runs, pairs, models, sessions;
static int model[2], context[2], open_error, pair_error, cancel_now, count = 2;
static transcribe_status result;
static zi_session *active;
static const char *description = "QUALCOMM Adreno(TM) 830";
static transcribe_abort_callback poll[2];
static void *arg[2];

transcribe_status transcribe_init_backends_ex(const struct transcribe_backend_init_params *p) {
    CHECK(++init_calls == 1);
    CHECK(p->allowed_backends == (TRANSCRIBE_BACKEND_MASK_CPU | TRANSCRIBE_BACKEND_MASK_OTHER));
    return TRANSCRIBE_OK;
}

transcribe_status transcribe_model_load_file(const char *path, const struct transcribe_model_load_params *p,
                                             struct transcribe_model **out) {
    CHECK(!strcmp(path, "nano.gguf"));
    int gpu = p->backend == TRANSCRIBE_BACKEND_AUTO;
    CHECK(gpu || p->backend == TRANSCRIBE_BACKEND_CPU);
    CHECK(models == gpu);
    if (open_error == gpu + 1) return TRANSCRIBE_ERR_OOM;
    *out = (void *)&model[models++];
    return TRANSCRIBE_OK;
}

transcribe_device_t transcribe_model_device(const struct transcribe_model *m) { return (void *)m; }

transcribe_status transcribe_device_get_info(transcribe_device_t d, struct transcribe_device_info *info) {
    int gpu = d == (void *)&model[1];
    info->kind = gpu && description ? "gpu" : "cpu";
    info->description = gpu && description ? description : "CPU";
    return TRANSCRIBE_OK;
}

transcribe_status transcribe_session_init(struct transcribe_model *m, const struct transcribe_session_params *p,
                                          struct transcribe_session **out) {
    CHECK(p->n_threads == 4 && m == (void *)&model[sessions]);
    if (open_error == 3 && sessions == 1) return TRANSCRIBE_ERR_BACKEND;
    *out = (void *)&context[sessions++];
    return TRANSCRIBE_OK;
}

int zi_pair_opencl(struct transcribe_session *cpu, struct transcribe_session *gpu) {
    CHECK(cpu == (void *)&context[0] && gpu == (void *)&context[1]);
    ++pairs;
    return pair_error;
}

void transcribe_model_free(struct transcribe_model *m) {
    CHECK(m && models > 0);
    --models;
}

void transcribe_session_free(struct transcribe_session *s) {
    CHECK(s && sessions > 0);
    CHECK(sessions != 2 || s == (void *)&context[0]); // Borrower first.
    --sessions;
}

void transcribe_set_abort_callback(struct transcribe_session *s, transcribe_abort_callback cb, void *data) {
    int gpu = s == (void *)&context[1];
    poll[gpu] = cb;
    arg[gpu] = data;
}

transcribe_status transcribe_run(struct transcribe_session *s, const float *pcm, int n,
                                 const struct transcribe_run_params *p) {
    CHECK(s == (void *)&context[0] && n == 1 && *pcm == 0.0f);
    CHECK(p->timestamps == TRANSCRIBE_TIMESTAMPS_WORD);
    ++runs;
    CHECK(!poll[0](arg[0]) && !poll[1](arg[1]));
    if (cancel_now) {
        zi_cancel(active);
        CHECK(poll[0](arg[0]) && poll[1](arg[1]));
    }
    return result;
}

int transcribe_n_words(const struct transcribe_session *s) {
    CHECK(s == (void *)&context[0]);
    return count;
}

static void open_pair(int expected) {
    CHECK(zi_open_backend("nano.gguf", 4, "opencl-encoder", &active) == expected);
    if (expected) CHECK(!active && !models && !sessions);
    else {
        CHECK(active && models == 2 && sessions == 2);
        CHECK(!strcmp(zi_backend(active), "gpu") && !strcmp(zi_device(active), description));
        CHECK(!zi_fallback_status(active));
    }
}

static int decode(void) {
    float pcm = 0.0f;
    return zi_run(active, &pcm, 1, NULL, 0);
}

int main(void) {
    open_error = 1;
    open_pair(TRANSCRIBE_ERR_OOM);
    open_error = 2;
    open_pair(TRANSCRIBE_ERR_OOM);
    open_error = 3;
    open_pair(TRANSCRIBE_ERR_BACKEND);
    open_error = 0;
    description = NULL;
    open_pair(TRANSCRIBE_ERR_BACKEND);
    description = "QUALCOMM Adreno(TM) 750";
    open_pair(TRANSCRIBE_ERR_BACKEND);
    CHECK(!pairs);
    description = "QUALCOMM Adreno(TM) 840";
    pair_error = TRANSCRIBE_ERR_BACKEND;
    open_pair(TRANSCRIBE_ERR_BACKEND);
    pair_error = 0;

    const transcribe_status errors[] = {TRANSCRIBE_ERR_BACKEND, TRANSCRIBE_ERR_OOM, TRANSCRIBE_ERR_OUTPUT_TRUNCATED,
                                        TRANSCRIBE_ERR_OUTPUT_REPETITION, TRANSCRIBE_OK};
    for (size_t i = 0; i < sizeof(errors) / sizeof(*errors); ++i) {
        open_pair(ZI_OK);
        count = 2;
        result = TRANSCRIBE_OK;
        cancel_now = 1;
        CHECK(decode() == ZI_ABORTED && !zi_word_count(active));
        zi_clear_cancel(active);
        cancel_now = 0;
        CHECK(decode() == ZI_OK && zi_word_count(active) == count);
        result = errors[i];
        if (result == TRANSCRIBE_OK) count = -1;
        CHECK(decode() == (int)(count < 0 ? TRANSCRIBE_ERR_BACKEND : result));
        CHECK(!zi_full_text(active) && !zi_word_count(active));
        int calls = runs;
        CHECK(decode() == TRANSCRIBE_ERR_BACKEND && runs == calls);
        zi_close(active);
        CHECK(!sessions && !models);
        description = "QUALCOMM Adreno(TM) 830";
    }
    return 0;
}
