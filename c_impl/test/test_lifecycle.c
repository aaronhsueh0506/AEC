/* test_lifecycle.c — lifecycle regression test, with the build's set (test_aec_new / test_aec_free: get_mem_size + init +
 * uninit in a block by default, create / destroy with HEAP_API=1).
 *
 * Leak check: an instance is one block of aec_get_mem_size() bytes that holds the Aec and every sub-module array (aec.c:
 * aec_carve()). This test repeatedly builds/processes/resets/ends an Aec (single-channel and array) so a leak checker
 * (`leaks --atExit`) run over it shows there is no per-cycle leak: a real leak would show up as N-times-repeated
 * allocations; a correct teardown stays flat regardless of the iteration count.
 *
 * Safety properties:
 *   - aec_uninit(NULL) (and aec_destroy(NULL) in a heap build) is a safe no-op.
 *   - Calling aec_uninit() twice on the same instance is safe: the second call sees the zeroed handle and returns. In a heap
 *     build, aec_destroy() on an ended aec_init() instance does nothing, and an aec_create() instance is freed (its pointer
 *     is dead).
 *   - An ended pool instance is refused by the entry points (aec.h, "A handle that is not ready"): process calls answer
 *     AEC_ERR_ARG and aec_get_linear() zeroes *out.
 *
 * Run from c_impl/:  make test-lifecycle
 * Leak check (macOS):  leaks --atExit -- "$(make -s print-bin-dir)/test_lifecycle"
 */
#define AUDIO_LIB_BUILD   /* test: both lifecycle sets are declared in a HEAP_API=1 build */
#include "aec.h"
#include "aec_internal.h"
#include "aec_view_internal.h"
#include "aec_pool_test_util.h"
#include "aec_test_new.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) \
    do { \
        if (!(cond)) { printf("FAIL: %s\n", (msg)); g_fail++; } \
        else         { printf("pass: %s\n", (msg)); g_pass++; } \
    } while (0)

/* One build -> 5 hops of process -> reset -> end cycle. Returns 1 on
 * success (matching this test's own pass/fail convention), 0 on any
 * failure. Uses a fresh zeroed near/far hop each call (silence in, silence
 * out is a fine smoke signal here — this test is about the allocation
 * lifecycle, not audio content; that is covered elsewhere, e.g.
 * test_static_aec.c / the render byte-identity gate). */
static int run_one_cycle(const AecConfig* cfg) {
    Aec *a = NULL;
    if ((a = test_aec_new(cfg)) == NULL) return 0;

    int hop = aec_hop_size(a);
    if (hop <= 0 || hop > 4096) { test_aec_free(a); return 0; }

    float mic[4096] = {0};
    float ref[4096] = {0};
    float out[4096];
    for (int i = 0; i < 5; ++i) {
        aec_process(a, mic, ref, out);
    }

    aec_reset(a);
    for (int i = 0; i < 5; ++i) {
        aec_process(a, mic, ref, out);
    }

    test_aec_free(a);
    return 1;
}

/* The same cycle on a four-microphone array instance: the block holds the control block, the lanes and the estimator. */
#ifndef AEC_NO_ARRAY
static int run_one_array_cycle(const AecConfig* cfg) {
    Aec* a = test_aec_new(cfg);
    if (!a) return 0;
    int hop = aec_hop_size(a);
    if (hop <= 0 || hop > 1024) { test_aec_free(a); return 0; }
    static float mics[1024 * AEC_ARRAY_MICS], ref[1024];
    for (int i = 0; i < 5; ++i) {
        if (aec_process_linear(a, mics, ref) != AEC_OK) { test_aec_free(a); return 0; }
    }
    aec_reset(a);
    for (int i = 0; i < 5; ++i) {
        if (aec_process_linear(a, mics, ref) != AEC_OK) { test_aec_free(a); return 0; }
    }
    test_aec_free(a);
    return 1;
}

static void test_array_cycles(int n_iters) {
    AecConfig cfg;
    aec_config_from_level(&cfg, AEC_LEVEL_BALANCED, 16000);
    cfg.n_mics = AEC_ARRAY_MICS;
    cfg.residual = AEC_RESIDUAL_STATE;
    int all_ok = 1;
    for (int i = 0; i < n_iters; ++i) {
        if (!run_one_array_cycle(&cfg)) { all_ok = 0; break; }
    }
    char label[96];
    snprintf(label, sizeof(label), "%d array build->process_linear(x5)->reset->process_linear(x5)->end cycles all succeed", n_iters);
    CHECK(all_ok, label);
}
#endif

static void test_cycles(int n_iters) {
    AecConfig cfg;
    aec_config_from_level(&cfg, AEC_LEVEL_BALANCED, 16000);

    int all_ok = 1;
    for (int i = 0; i < n_iters; ++i) {
        if (!run_one_cycle(&cfg)) { all_ok = 0; break; }
    }

    char label[96];
    snprintf(label, sizeof(label),
             "%d build->process(x5)->reset->process(x5)->end cycles all succeed",
             n_iters);
    CHECK(all_ok, label);
}

/* Ending NULL is a safe no-op. */
static void test_end_null(void) {
    aec_uninit(NULL);
    CHECK(1, "aec_uninit(NULL) does not crash");
#ifdef AUDIO_HEAP_API
    aec_destroy(NULL);
    CHECK(1, "aec_destroy(NULL) does not crash");
#endif
}

/* The process and view entry points on an ended pool instance (the pool is still alive). */
static void check_destroyed_single(Aec* a, const char* what) {
    static float mic[4096], ref[4096], out[4096];
    AecLinearView lv;
    char msg[96];
    size_t n, declared;
    memset(&lv, 0x5A, sizeof lv);
    lv.struct_size = sizeof lv;
    snprintf(msg, sizeof msg, "%s: aec_process is refused", what);
    CHECK(aec_process(a, mic, ref, out) == AEC_ERR_ARG, msg);
    snprintf(msg, sizeof msg, "%s: aec_process_linear is refused", what);
    CHECK(aec_process_linear(a, mic, ref) == AEC_ERR_ARG, msg);
    snprintf(msg, sizeof msg, "%s: aec_process_linear_shared_far_from answers AEC_ERR_ARG", what);
    CHECK(aec_process_linear_shared_far_from(a, mic, ref, NULL) == AEC_ERR_ARG, msg);
    snprintf(msg, sizeof msg, "%s: aec_get_linear is refused", what);
    CHECK(aec_get_linear(a, &lv) == AEC_ERR_ARG, msg);
    snprintf(msg, sizeof msg, "%s: aec_get_linear zeroes *out but struct_size", what);
    memcpy(&declared, &lv, sizeof declared);
    for (n = sizeof declared; n < sizeof lv; ++n) if (((unsigned char*)&lv)[n]) break;
    CHECK(declared == sizeof lv && n == sizeof lv, msg);
}

#ifdef AUDIO_HEAP_API
/* aec_destroy() frees the block that holds an aec_create() instance, so the pointer is dead afterwards; a new aec_create()
 * builds a working instance. */
static void test_destroy_heap(void) {
    AecConfig cfg;
    aec_config_from_level(&cfg, AEC_LEVEL_BALANCED, 16000);

    Aec *a = NULL;
    int created = ((a = aec_create(&cfg)) != NULL);
    CHECK(created, "destroy (heap path): aec_create() succeeds");
    if (!created) return;

    int hop = aec_hop_size(a);
    float mic[4096] = {0}, ref[4096] = {0}, out[4096];
    if (hop > 0 && hop <= 4096) aec_process(a, mic, ref, out);

    aec_destroy(a);
    created = ((a = aec_create(&cfg)) != NULL);
    CHECK(created && aec_hop_size(a) == hop, "destroy (heap path): aec_create() after a destroy builds the same instance");
    aec_destroy(a);
}
#endif

static void test_double_uninit(void) {
    AecConfig cfg;
    aec_config_from_level(&cfg, AEC_LEVEL_BALANCED, 16000);

    size_t sz = aec_get_mem_size(&cfg);
    CHECK(sz > 0, "double uninit: aec_get_mem_size() > 0");
    if (sz == 0) return;

    void* pool = aec_test_pool_alloc(sz);
    CHECK(pool != NULL, "double uninit: aligned pool");
    if (!pool) return;

    Aec* a = aec_init(pool, sz, &cfg);
    CHECK(a != NULL, "double uninit: aec_init() succeeds");
    if (!a) { free(pool); return; }

    int hop = aec_hop_size(a);
    float mic[4096] = {0}, ref[4096] = {0}, out[4096];
    if (hop > 0 && hop <= 4096) aec_process(a, mic, ref, out);

    aec_uninit(a);
    aec_uninit(a);   /* the second call sees the zeroed handle */
    CHECK(1, "double uninit: second aec_uninit() does not crash");
#ifdef AUDIO_HEAP_API
    aec_destroy(a);   /* an ended aec_init() instance: nothing to free */
    CHECK(1, "double uninit: aec_destroy() on an ended aec_init() instance does not crash");
#endif
    check_destroyed_single(a, "ended pool handle");

    free(pool);
}

static float view_noise(uint32_t* s) {
    *s = *s * 1664525u + 1013904223u;
    return ((float)(*s >> 8) / 16777216.0f - 0.5f) * 0.4f;
}

/* The public views carry the fields a caller outside the library reads, the complete ones (aec_view_internal.h) the rest: after the
 * same hop both getters agree on every public field, the complete linear view has the main filter's spectra, and a short struct_size
 * is refused with the record untouched. */
static int public_views_match(const Aec* a, int expect_residual) {
    AecLinearView lv;
    AecLinearViewFull lf;
    AecResidualView rv;
    AecResidualViewFull rf;
    int ok = 1;
    memset(&lv, 0, sizeof lv); lv.struct_size = sizeof lv;
    memset(&lf, 0, sizeof lf); lf.struct_size = sizeof lf;
    if (aec_get_linear(a, &lv) != AEC_OK || aec_get_linear_full(a, &lf) != AEC_OK) return 0;
    ok = ok && lv.hop_size == lf.hop_size && lv.linear_hop == lf.linear_hop && lv.aligned_far_hop == lf.aligned_far_hop &&
         lv.delay_samples == lf.delay_samples && lv.delay_confidence == lf.delay_confidence && lv.delay_state == lf.delay_state &&
         lv.far_power == lf.far_power && lv.dt_indicator == lf.dt_indicator && lv.saturation_level == lf.saturation_level &&
         lv.filter_converged == lf.filter_converged;
    ok = ok && lf.n_freqs == lf.hop_size + 1 && lf.echo_spec && lf.near_spec && lf.far_spec;
    if (expect_residual) {
        memset(&rv, 0, sizeof rv); rv.struct_size = sizeof rv;
        memset(&rf, 0, sizeof rf); rf.struct_size = sizeof rf;
        if (aec_get_residual(a, &rv) != AEC_OK || aec_get_residual_full(a, &rf) != AEC_OK) return 0;
        ok = ok && rv.n_freqs == rf.n_freqs && rv.hop_size == rf.hop_size && rv.formed_hop == rf.formed_hop &&
             rv.error_spec == rf.error_spec && rv.echo_spec == rf.echo_spec && rv.near_spec == rf.near_spec &&
             rv.far_spec == rf.far_spec && rv.base_spec == rf.base_spec && rv.guard_active == rf.guard_active &&
             rv.res_gain == rf.res_gain && rv.r2 == rf.r2 && rv.comfort_noise == rf.comfort_noise &&
             rv.usable_linear == rf.usable_linear && rv.post_reset_serial == rf.post_reset_serial &&
             rv.all_converged == rf.all_converged && rv.max_dt == rf.max_dt && rv.max_saturation == rf.max_saturation &&
             rv.clock_drift == rf.clock_drift && rv.guard_lanes == rf.guard_lanes && rv.far_hop == rf.far_hop;
    }
    memset(&lv, 0x5A, sizeof lv);
    lv.struct_size = sizeof lv - 1;
    ok = ok && aec_get_linear(a, &lv) == AEC_ERR_ARG && lv.struct_size == sizeof lv - 1 && ((unsigned char*)&lv)[sizeof lv - 1] == 0x5A;
    return ok;
}

static void test_public_views(void) {
    static float mic[512], ref[512], out[512];
    AecConfig cfg;
    Aec* a;
    uint32_t rng = 7u;
    int h, i, hop, ok = 1;
    aec_config_from_level(&cfg, AEC_LEVEL_BALANCED, 16000);
    a = test_aec_new(&cfg);
    CHECK(a != NULL, "public views: single-channel instance");
    if (!a) return;
    hop = aec_hop_size(a);
    for (h = 0; h < 40; ++h) {
        for (i = 0; i < hop; ++i) { ref[i] = view_noise(&rng); mic[i] = 0.5f * ref[i] + 0.1f * view_noise(&rng); }
        if (aec_process(a, mic, ref, out) != AEC_OK) ok = 0;
    }
    CHECK(ok && public_views_match(a, 1), "public views: single channel, public fields equal the complete views'");
    test_aec_free(a);
#ifndef AEC_NO_ARRAY
    {
        static float mics[512 * 4];
        static Complex w[4 * 257];
        AecBeam beam;
        int k;
        aec_config_from_level(&cfg, AEC_LEVEL_BALANCED, 16000);
        cfg.n_mics = AEC_ARRAY_MICS;
        cfg.residual = AEC_RESIDUAL_ESTIMATE;
        a = test_aec_new(&cfg);
        CHECK(a != NULL, "public views: array instance");
        if (!a) return;
        hop = aec_hop_size(a);
        for (k = 0; k < 4 * (hop + 1); ++k) { w[k].r = 0.25f; w[k].i = 0.0f; }
        beam.weights = w;
        beam.beamformed_error = NULL;
        ok = 1;
        for (h = 0; h < 40; ++h) {
            for (i = 0; i < hop; ++i) {
                int c;
                ref[i] = view_noise(&rng);
                for (c = 0; c < 4; ++c) mics[i * 4 + c] = 0.5f * ref[i] + 0.1f * view_noise(&rng);
            }
            if (aec_process_linear(a, mics, ref) != AEC_OK || aec_process_residual(a, &beam) != AEC_OK) ok = 0;
        }
        CHECK(ok && public_views_match(a, 1), "public views: array, public fields equal the complete views'");
        test_aec_free(a);
    }
#endif
}

int main(void) {
    int iters[] = { 1, 10, 1000 };
    for (size_t i = 0; i < sizeof(iters) / sizeof(iters[0]); ++i) {
        test_cycles(iters[i]);
    }
#ifndef AEC_NO_ARRAY
    test_array_cycles(10);
    test_array_cycles(100);
#endif

    test_public_views();
    test_end_null();
#ifdef AUDIO_HEAP_API
    test_destroy_heap();
#endif
    test_double_uninit();

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0) printf("PASS\n");
    return g_fail ? 1 : 0;
}
