// Exercise the adapter with driver failures, without a model or GPU.
// The executable supplies the runtime entry points that touch hardware.
#include "inference.h"
#include <transcribe.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static int init_calls, loads, runs, cpu, cancel_now;
static transcribe_status load_error, run_error, cpu_error;
static zi_session *active;
static float pcm;

transcribe_status transcribe_init_backends_ex(const struct transcribe_backend_init_params *p) {
    CHECK(++init_calls == 1);
    CHECK(p->allowed_backends == (TRANSCRIBE_BACKEND_MASK_CPU | TRANSCRIBE_BACKEND_MASK_VULKAN));
    return TRANSCRIBE_OK;
}

transcribe_status transcribe_model_load_file(const char *path, const struct transcribe_model_load_params *p,
                                             struct transcribe_model **out) {
    CHECK(!strcmp(path, "model"));
    ++loads;
    cpu = p->backend == TRANSCRIBE_BACKEND_CPU;
    if (cpu && cpu_error) return cpu_error;
    if (!cpu && load_error) return load_error;
    *out = (void *)&loads;
    return TRANSCRIBE_OK;
}

transcribe_device_t transcribe_model_device(const struct transcribe_model *m) { return (void *)m; }
transcribe_status transcribe_device_get_info(transcribe_device_t d, struct transcribe_device_info *info) {
    info->kind = cpu ? "cpu" : "vulkan";
    info->description = "test";
    return TRANSCRIBE_OK;
}

transcribe_status transcribe_session_init(struct transcribe_model *m, const struct transcribe_session_params *p,
                                         struct transcribe_session **out) {
    CHECK(p->n_threads == 3);
    *out = (void *)m;
    return TRANSCRIBE_OK;
}
void transcribe_model_free(struct transcribe_model *m) {}
void transcribe_session_free(struct transcribe_session *s) {}
void transcribe_set_abort_callback(struct transcribe_session *s, transcribe_abort_callback cb, void *data) {}
int transcribe_n_words(const struct transcribe_session *s) { return cpu ? 1 : 2; }

transcribe_status transcribe_run(struct transcribe_session *s, const float *audio, int n,
                                 const struct transcribe_run_params *p) {
    CHECK(audio == &pcm && n == 1 && !strcmp(p->language, "en"));
    CHECK(p->transcript_style == TRANSCRIBE_TRANSCRIPT_STYLE_VERBATIM);
    ++runs;
    if (cancel_now) zi_cancel(active);
    return cpu ? TRANSCRIBE_OK : run_error;
}

static int decode(void) { return zi_run(active, &pcm, 1, "en", 1); }

int main(void) {
    CHECK(zi_open_backend("model", 3, "invalid", &active) == ZI_INVALID_ARGUMENT && !active);
    CHECK(!zi_open_backend("model", 3, "vulkan", &active));
    CHECK(!decode() && zi_word_count(active) == 2);
    run_error = TRANSCRIBE_ERR_ABORTED;
    CHECK(decode() == ZI_ABORTED && !zi_word_count(active) && loads == 1 && runs == 2);
    run_error = TRANSCRIBE_ERR_BACKEND;
    CHECK(!decode() && loads == 2 && runs == 4 && zi_word_count(active) == 1);
    CHECK(zi_fallback_status(active) == run_error && !strcmp(zi_backend(active), "cpu"));
    CHECK(!decode() && loads == 2 && runs == 5);
    zi_close(active);

    CHECK(!zi_open_backend("model", 3, "vulkan", &active));
    cancel_now = 1;
    CHECK(decode() == ZI_ABORTED && loads == 3 && runs == 6 && !zi_word_count(active));
    CHECK(decode() == ZI_ABORTED && runs == 6);
    cancel_now = 0;
    zi_clear_cancel(active);
    CHECK(!decode() && loads == 4 && runs == 7);
    zi_close(active);

    load_error = TRANSCRIBE_ERR_OOM;
    CHECK(!zi_open_backend("model", 3, "vulkan", &active));
    CHECK(zi_fallback_status(active) == load_error && cpu && loads == 6);
    zi_close(active);
    CHECK(!zi_open_cohere("model", 3, &active) && cpu && !zi_fallback_status(active));
    zi_close(active);
    load_error = TRANSCRIBE_OK;
    CHECK(!zi_open_backend("model", 3, "vulkan", &active));
    run_error = TRANSCRIBE_ERR_NOT_IMPLEMENTED;
    cpu_error = TRANSCRIBE_ERR_OOM;
    CHECK(decode() == ZI_OUT_OF_MEMORY && runs == 8);
    CHECK(!zi_backend(active) && !zi_word_count(active) && !zi_full_text(active));
    cpu_error = TRANSCRIBE_OK;
    CHECK(!decode() && runs == 9 && cpu && zi_fallback_status(active) == run_error);
    zi_close(active);
    return 0;
}
