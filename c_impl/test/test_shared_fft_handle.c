/* test_shared_fft_handle.c -- shared-FFT-handle regression test.
 *
 * An instance shares exactly ONE FftHandle across the sub-modules (main_filter.base.fft, shadow_filter.fft, post_fft), all at
 * the same fft_size: aec_carve() constructs it once in the instance's block and hands the same pointer to
 * pbfdkf_init_static()/pbfdaf_init_static() via their required `shared_fft` parameter. This test proves:
 *   1. All three FftHandle pointers on a live instance are the exact SAME address, not merely equal-sized objects, across
 *      the 3 contracted grids x shadow on/off. Per-sub-module private handles would fail it immediately.
 *   2. The shared identity survives aec_reset() (reset clears state, never re-carves the pool/arena).
 *   3. Both the build's own construction (aec_tcfg_new: aec_init in its own block, aec_create with HEAP_API=1) and
 *      aec_init() in a caller pool share the handle.
 *   4. Audio is identical with and without sharing, so only the pointer identity can pin the ownership invariant; the
 *      byte-equal aec_wav render gate covers the audio side.
 *
 * Build (standalone, from c_impl/):
 *   make -C ../../audiolib/common BACKEND=ne10 lib
 *   gcc -Wall -Wextra -O2 -ffp-contract=off -std=gnu99 -Iinclude -Iexample \
 *       -I../../audiolib/common/include \
 *       -I../../audiolib/common \
 *       test/test_shared_fft_handle.c $(find src -name '*.c') \
 *       $(make -s -C ../../audiolib/common BACKEND=ne10 print-lib-path) -lm \
 *       -o bin/test_shared_fft_handle
 * Run:
 *   ./bin/test_shared_fft_handle
 * Also wired into the Makefile: `make test-shared-fft-handle`.
 */
#define AUDIO_LIB_BUILD   /* test: both lifecycle sets are declared in a HEAP_API=1 build */
#include "aec.h"
#include "aec_white_box.h"
#include "aec_test_tuning.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "aec_test_new.h"

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) \
    do { \
        if (!(cond)) { printf("FAIL: %s\n", (msg)); g_fail++; } \
        else         { printf("pass: %s\n", (msg)); g_pass++; } \
    } while (0)

static void check_shared_identity(const Aec* a, int enable_shadow, const char* label) {
    char msg[192];
    snprintf(msg, sizeof(msg), "%s: post_fft is non-NULL", label);
    CHECK(a->post_fft != NULL, msg);

    snprintf(msg, sizeof(msg), "%s: main filter's FftHandle IS post_fft (same pointer)", label);
    CHECK(a->main_filter.base.fft == a->post_fft, msg);

    if (enable_shadow) {
        snprintf(msg, sizeof(msg), "%s: shadow filter's FftHandle IS post_fft (same pointer)", label);
        CHECK(a->shadow_filter.fft == a->post_fft, msg);
    }
}

/* The build's construction (aec_tcfg_new), across the 3 contracted grids (see pipelines/README.md "Parameter
 * Alignment") x shadow on/off. */
static void test_shared_identity_heap(int sample_rate, int fft_size, int enable_shadow) {
    AecTestCfg cfg;
    aec_tcfg_from_level(&cfg, AEC_LEVEL_BALANCED, sample_rate);
    if (fft_size > 0) cfg.c.fft_size = fft_size;
    cfg.t.enable_shadow = enable_shadow;

    Aec *a = NULL;
    char label[128];
    snprintf(label, sizeof(label), "heap sr=%d/fft=%d/shadow=%d", sample_rate, cfg.c.fft_size, enable_shadow);
    char msg[192];
    snprintf(msg, sizeof(msg), "%s: aec_tcfg_new()", label);
    CHECK((a = aec_tcfg_new(&cfg)) != NULL, msg);

    check_shared_identity(a, enable_shadow, label);

    /* Survives a hop of real processing (nothing about normal use should
     * ever reassign a->post_fft or the sub-modules' fft pointers). */
    int hop = aec_hop_size(a);
    if (hop > 0 && hop <= 4096) {
        float mic[4096] = {0}, ref[4096] = {0}, out[4096];
        aec_process(a, mic, ref, out);
        snprintf(msg, sizeof(msg), "%s: identity survives a real aec_process() hop", label);
        CHECK(a->main_filter.base.fft == a->post_fft, msg);
    }

    /* Survives aec_reset(): reset clears state, never re-carves the arena,
     * so the handle pointers themselves must be untouched. */
    aec_reset(a);
    snprintf(msg, sizeof(msg), "%s: identity survives aec_reset()", label);
    CHECK(a->main_filter.base.fft == a->post_fft, msg);
    if (enable_shadow) {
        snprintf(msg, sizeof(msg), "%s: shadow identity survives aec_reset()", label);
        CHECK(a->shadow_filter.fft == a->post_fft, msg);
    }

    test_aec_free(a);
}

/* aec_init() in a caller-owned pool. */
static void test_shared_identity_static(int sample_rate, int fft_size, int enable_shadow) {
    AecTestCfg cfg;
    aec_tcfg_from_level(&cfg, AEC_LEVEL_BALANCED, sample_rate);
    if (fft_size > 0) cfg.c.fft_size = fft_size;
    cfg.t.enable_shadow = enable_shadow;

    size_t need = aec_tcfg_mem_size(&cfg);
    char label[128];
    snprintf(label, sizeof(label), "static sr=%d/fft=%d/shadow=%d", sample_rate, cfg.c.fft_size, enable_shadow);
    char msg[192];
    snprintf(msg, sizeof(msg), "%s: aec_get_mem_size() > 0", label);
    CHECK(need > 0, msg);
    if (need == 0) return;

    void* pool = NULL;
    if (posix_memalign(&pool, 16, need) != 0 || !pool) {
        snprintf(msg, sizeof(msg), "%s: posix_memalign", label);
        CHECK(0, msg);
        return;
    }

    Aec* a = aec_tcfg_init(pool, need, &cfg);
    snprintf(msg, sizeof(msg), "%s: aec_init()", label);
    CHECK(a != NULL, msg);
    if (!a) { free(pool); return; }

    check_shared_identity(a, enable_shadow, label);

    aec_uninit(a);   /* genuine no-op on the pool path except the NE10
                        * twiddle-config teardown; caller still owns `pool`. */
    free(pool);
}

int main(void) {
    static const int grids[][1] = { {0}, {512}, {0} };
    static const int rates[]    = { 16000, 16000, 48000 };
    for (int g = 0; g < 3; ++g) {
        for (int shadow = 0; shadow <= 1; ++shadow) {
            test_shared_identity_heap(rates[g], grids[g][0], shadow);
            test_shared_identity_static(rates[g], grids[g][0], shadow);
        }
    }

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0) printf("PASS\n");
    return g_fail ? 1 : 0;
}
