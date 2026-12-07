/* test_duty_census.c -- regression test for the matched-filter duty-cycle engagement census (Aec::duty_hops_total /
 * duty_hops_run, surfaced through AecDebugStatus). duty_hops_run / duty_hops_total is the realised engagement of the duty
 * machine, which re-arms every time the estimate moves, so on an unstable echo path the analysis never decimates at all.
 * The census makes the saving a number a bench (or example/aec_wav.c's one-line report) can print every run.
 *
 * What this test proves (nothing else in the suite does):
 *   1. duty_hops_total counts EVERY hop through the delay block under AEC_DELAY_MATCHED: it equals the number of
 *      aec_process() calls.
 *   2. duty_hops_run is strictly LESS than the total on a stable echo path. A census wired to a plain hop counter instead
 *      of run_filter, or a duty machine that never arms, makes run == total and turns this red. The signal is a fixed
 *      single-tap echo held for 3 s, the condition the duty machine is designed to decimate (estimate solid and unchanged
 *      for delay_est_init_s).
 *   3. The realised engagement lands in the decimated regime: with a 0.5 s period (opt-in; the default 0.0 analyses every
 *      hop) at a 128-sample hop, K = 12, so a machine that arms early tends toward 1/K engagement plus the un-armed
 *      warm-up. Asserted as a band (>0%, <60%), since the exact figure depends on how fast the estimate goes solid.
 *   4. Only AEC_DELAY_MATCHED constructs a matched filter to decimate (aec.h `has_delay`): FIXED and EXTERNAL_ALIGNED
 *      leave both counters at 0 because has_delay is 0 and the duty block never runs. This guards the reporting path from
 *      dividing by zero and from claiming a saving on a machine that was never built.
 *   5. aec_reset() zeroes the census (the "cumulative since aec_create/aec_init/aec_reset" contract on AecDebugStatus),
 *      and counting resumes afterwards.
 *   6. AecDebugStatus::delay_confidence is three-state and never reads a DelayAec that was never constructed: MATCHED
 *      tracks the estimator (a 5-hop run reports strictly less than a converged 3 s one), while FIXED and EXTERNAL_ALIGNED
 *      report a constant 1.0 because their alignment is a caller contract. A reporting path that read the
 *      never-initialised struct would answer 0.0.
 *   7. The ERLE watchdog leaks the retimed per-hop amount (Aec::duty_erle_leak_db), reconstructed bit-exactly from the
 *      peak trajectory. test_rate_structural (d2)/(d2b) pin the field's value; only this proves the watchdog branch reads it.
 *   8. The shared duty gate steps exactly: it arms after hold_hops consecutive stable estimates, then runs one hop in
 *      period_hops; aec_ring_write/aec_ring_read round-trip a wrapping copy at a nonzero offset.
 *
 * The census is diagnostic and must not perturb the signal path; this test does not assert that.
 *
 * Build (standalone, from c_impl/):
 *   make -C ../../audiolib/common BACKEND=ne10 lib
 *   gcc -Wall -Wextra -O2 -ffp-contract=off -std=gnu99 -Iinclude -Iexample \
 *       -I../../audiolib/common/include \
 *       -I../../audiolib/common \
 *       test/test_duty_census.c $(find src -name '*.c') \
 *       $(make -s -C ../../audiolib/common BACKEND=ne10 print-lib-path) -lm \
 *       -o bin/test_duty_census
 * Run:  ./bin/test_duty_census
 * Also wired into the Makefile: `make test-duty-census`.
 */
#define AUDIO_LIB_BUILD   /* test: both lifecycle sets are declared in a HEAP_API=1 build */
#include "aec.h"
#include "aec_pool_test_util.h"
#include "aec_test_tuning.h"
#include "aec_array_internal.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "aec_test_new.h"

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) \
    do { \
        if (!(cond)) { printf("FAIL: %s\n", (msg)); g_fail++; } \
        else         { printf("pass: %s\n", (msg)); g_pass++; } \
    } while (0)

#define SR         16000
#define HOP        128
#define SECONDS    3
#define N_SAMPLES  (SR * SECONDS)
#define DELAY      2400              /* 150 ms @ 16 kHz -- well inside reach */

static float g_far[N_SAMPLES + DELAY];
static float g_near[N_SAMPLES + DELAY];
static float g_out[HOP];

static unsigned g_rng_state = 0x5EED1234u;
static float rng_uniform(float amp) { return aec_test_rng_uniform(&g_rng_state, amp); }

/* far = white noise; near = far delayed by DELAY and attenuated. A FIXED
 * delay for the whole run: the duty machine only decimates once the estimate
 * has been solid AND unchanged, so a moving echo path would legitimately hold
 * it at full rate and check 2 would be measuring the stimulus, not the code. */
static void build_signals(void) {
    int i;
    g_rng_state = 0x5EED1234u;
    for (i = 0; i < N_SAMPLES + DELAY; ++i) g_far[i] = rng_uniform(0.35f);
    for (i = 0; i < N_SAMPLES + DELAY; ++i)
        g_near[i] = (i >= DELAY) ? 0.5f * g_far[i - DELAY] : 0.0f;
}

/* Second stimulus, for check 7 only: the same converging echo path for the first WD_CLEAN_S seconds, then an independent
 * near-end noise floor on top. build_signals()' signal cannot serve: its windowed ERLE only climbs, so the watchdog's decay
 * branch is never taken and a leak check driven by it would pass over an empty loop. The added near-end raises the error
 * energy without touching the echo path, so erle_windowed falls back below its running peak while the delay estimate stays
 * put and the duty machine stays armed, the state the decay branch lives in. Sized by measurement: 3 s of clean echo is
 * enough for this topology to converge and arm, and a 2 s tail yields 248 decay hops. */
#define WD_SECONDS   5
#define WD_CLEAN_S   3
#define WD_SAMPLES   (SR * WD_SECONDS)
#define WD_HOPS      (WD_SAMPLES / HOP)
static float g_wd_far[WD_SAMPLES + DELAY];
static float g_wd_near[WD_SAMPLES + DELAY];

static void build_watchdog_signals(void) {
    int i;
    g_rng_state = 0x0DDBA11u;
    for (i = 0; i < WD_SAMPLES + DELAY; ++i) g_wd_far[i] = rng_uniform(0.35f);
    for (i = 0; i < WD_SAMPLES + DELAY; ++i)
        g_wd_near[i] = (i >= DELAY) ? 0.5f * g_wd_far[i - DELAY] : 0.0f;
    for (i = SR * WD_CLEAN_S; i < WD_SAMPLES + DELAY; ++i)
        g_wd_near[i] += rng_uniform(0.05f);
}

/* Run `hops` hops under the given delay_mode and return the census through
 * *total / *run, plus the polled delay_confidence through *conf (check 6).
 * fixed_delay_samples is only meaningful (and only applied) for
 * AEC_DELAY_FIXED; every other mode keeps the level default (-1). */
static int run_case(AecDelayMode mode, int fixed_delay_samples, int hops,
                    unsigned long long* total, unsigned long long* run,
                    float* conf) {
    AecTestCfg cfg;
    Aec *aec = NULL;
    AecDebugStatus st;
    int i;

    aec_tcfg_from_level(&cfg, AEC_LEVEL_BALANCED, SR);
    /* The DEFAULT is 0.0 (full-rate, matches Python). This test's whole
     * point is measuring the decimation machine itself, which only engages
     * when opted into explicitly, so opt in here for the census below. */
    cfg.t.delay_est_period_s = 0.5f;
    cfg.c.delay_mode = mode;
    if (mode == AEC_DELAY_FIXED) cfg.c.fixed_delay_samples = fixed_delay_samples;
    if ((aec = aec_tcfg_new(&cfg)) == NULL) return -1;

    for (i = 0; i < hops; ++i)
        aec_process(aec, &g_near[i * HOP], &g_far[i * HOP], g_out);

    aec_debug_status(aec, &st);
    *total = st.duty_hops_total;
    *run   = st.duty_hops_run;
    *conf  = st.delay_confidence;
    test_aec_free(aec);
    return 0;
}

int main(void) {
    unsigned long long total = 0, run = 0;
    float conf = -1.0f, conf_matched = -1.0f;
    const int hops = N_SAMPLES / HOP;
    char msg[192];

    build_signals();
    build_watchdog_signals();

    /* ---- 1/2/3: AEC_DELAY_MATCHED ----------------------------------------- */
    if (run_case(AEC_DELAY_MATCHED, -1, hops, &total, &run, &conf) != 0) {
        printf("FAIL: aec_create (MATCHED)\n");
        return 1;
    }
    snprintf(msg, sizeof msg,
             "duty_hops_total == hops processed (%llu == %d)",
             total, hops);
    CHECK(total == (unsigned long long)hops, msg);

    snprintf(msg, sizeof msg,
             "duty_hops_run < duty_hops_total on a stable echo path "
             "(%llu < %llu)", run, total);
    CHECK(run < total, msg);

    CHECK(run > 0, "duty_hops_run > 0 (the matched filter did run)");

    {
        double eng = total ? 100.0 * (double)run / (double)total : -1.0;
        snprintf(msg, sizeof msg,
                 "engagement in the decimated band 0%%<e<60%% (%.2f%%)", eng);
        CHECK(eng > 0.0 && eng < 60.0, msg);
    }

    /* ---- 6a: MATCHED reports the ESTIMATOR's confidence, dynamically. After 3 s of a fixed single-tap echo the value is on
     *          the converged end of delay_aec_confidence's 0.0/0.5/1.0 ladder; after 5 hops it cannot have got there yet, so
     *          the same query must return strictly less. Pinning the long run alone would also pass against a helper that
     *          returned a legal constant, which is what the other two modes do. */
    conf_matched = conf;
    snprintf(msg, sizeof msg,
             "MATCHED delay_confidence is on the estimator's ladder after 3 s "
             "(0.5/1.0, got %.2f)", (double)conf_matched);
    CHECK(conf_matched == 0.5f || conf_matched == 1.0f, msg);
    {
        unsigned long long cold_total = 0, cold_run = 0;
        float conf_cold = -1.0f;
        if (run_case(AEC_DELAY_MATCHED, -1, 5, &cold_total, &cold_run,
                     &conf_cold) != 0) {
            printf("FAIL: aec_create (MATCHED, cold)\n");
            return 1;
        }
        snprintf(msg, sizeof msg,
                 "MATCHED delay_confidence tracks the estimator (5 hops %.2f "
                 "< 3 s %.2f), not a constant",
                 (double)conf_cold, (double)conf_matched);
        CHECK(conf_cold < conf_matched, msg);
    }

    /* ---- 4: AEC_DELAY_FIXED and AEC_DELAY_EXTERNAL_ALIGNED — no estimator
     *        is ever constructed (has_delay == 0 in both), so the duty block
     *        never runs and both counters stay at 0 for the same structural
     *        reason, not two different ones. ------------------------------- */
    if (run_case(AEC_DELAY_FIXED, DELAY + HOP, hops, &total, &run, &conf) != 0) {
        printf("FAIL: aec_create (FIXED)\n");
        return 1;
    }
    CHECK(total == 0 && run == 0,
          "AEC_DELAY_FIXED leaves both census counters at 0 (no estimator)");
    /* ---- 6b ---- */
    snprintf(msg, sizeof msg,
             "AEC_DELAY_FIXED delay_confidence == 1.0 (measured out of band, "
             "got %.2f)", (double)conf);
    CHECK(conf == 1.0f, msg);

    if (run_case(AEC_DELAY_EXTERNAL_ALIGNED, -1, hops, &total, &run,
                 &conf) != 0) {
        printf("FAIL: aec_create (EXTERNAL_ALIGNED)\n");
        return 1;
    }
    CHECK(total == 0 && run == 0,
          "AEC_DELAY_EXTERNAL_ALIGNED leaves both census counters at 0 "
          "(no estimator)");
    /* ---- 6c: the caller contracted that ref arrives aligned, so there is no uncertainty to report, and specifically
     *          not the 0.0 a read of the never-constructed DelayAec would produce. Same value aec_get_linear()
     *          reports for this mode. */
    snprintf(msg, sizeof msg,
             "AEC_DELAY_EXTERNAL_ALIGNED delay_confidence == 1.0 (caller "
             "contract, not a never-built estimator's 0.0; got %.2f)",
             (double)conf);
    CHECK(conf == 1.0f, msg);

    /* ---- 5: reset zeroes the census, MATCHED mode -------------------------- */
    {
        AecConfig cfg;
        Aec *aec = NULL;
        AecDebugStatus st;
        int i;

        aec_config_from_level(&cfg, AEC_LEVEL_BALANCED, SR);
        if ((aec = test_aec_new(&cfg)) == NULL) {
            printf("FAIL: aec_create (reset case)\n");
            return 1;
        }
        for (i = 0; i < hops; ++i)
            aec_process(aec, &g_near[i * HOP], &g_far[i * HOP], g_out);
        aec_debug_status(aec, &st);
        CHECK(st.duty_hops_total > 0, "census non-zero before reset (control)");

        aec_reset(aec);
        aec_debug_status(aec, &st);
        CHECK(st.duty_hops_total == 0 && st.duty_hops_run == 0,
              "aec_reset zeroes the census");

        /* And it counts again afterwards -- a reset that left the counters
         * permanently stuck at zero would also pass the check above. */
        for (i = 0; i < 10; ++i)
            aec_process(aec, &g_near[i * HOP], &g_far[i * HOP], g_out);
        aec_debug_status(aec, &st);
        CHECK(st.duty_hops_total == 10,
              "census resumes counting after reset");
        test_aec_free(aec);
    }

    /* ---- 7: the ERLE watchdog leaks the RETIMED amount, on the audio path.
     *
     * The leak is the machine's only wall-clock rate: a bare 0.001f per hop is 0.1 dB/s only on the 10 ms grid it was
     * calibrated on, and 0.125 dB/s at this test's 8 ms hop. Aec::duty_erle_leak_db carries it, derived once at carve
     * time; test_rate_structural (d2)/(d2b) assert its value at all four shipped grids and its bit-exactness at the
     * authoring grid. They cannot show that the watchdog READS it, so this walks the leaky peak hop by hop: on every hop
     * where the peak decayed, the new peak must be exactly the previous one minus duty_erle_leak_db (the identical float
     * operation, so bit-exact). Coverage is asserted, not assumed: a stimulus that never arms the duty machine would
     * satisfy an empty loop. ------------------------------- */
    {
        AecConfig cfg;
        Aec *aec = NULL;
        int i, leak_hops = 0, mismatches = 0;

        aec_config_from_level(&cfg, AEC_LEVEL_BALANCED, SR);
        if ((aec = test_aec_new(&cfg)) == NULL) {
            printf("FAIL: aec_create (watchdog leak case)\n");
            return 1;
        }

        /* 0.1 dB/s at this grid's 8 ms hop. Stated as the arithmetic rather
         * than as a magic literal so the intent survives a grid change; the
         * bit-exactness claim belongs to the authoring grid, not this one. */
        snprintf(msg, sizeof msg,
                 "duty_erle_leak_db = 0.1 dB/s x %d/%d s hop (%.9g/hop)",
                 HOP, SR, (double)aec->duty.erle_leak_db);
        CHECK(fabs((double)aec->duty.erle_leak_db * SR / HOP - 0.1) <= 1e-6,
              msg);
        snprintf(msg, sizeof msg,
                 "the 8 ms hop does NOT carry the 10 ms literal (%.9g != "
                 "0.001)", (double)aec->duty.erle_leak_db);
        CHECK(aec->duty.erle_leak_db != 0.001f, msg);

        for (i = 0; i < WD_HOPS; ++i) {
            float prev_peak = aec->duty.erle_peak;
            int   prev_active = aec->duty.active;
            aec_process(aec, &g_wd_near[i * HOP], &g_wd_far[i * HOP], g_out);
            /* Only the steady decay branch is reconstructible here: arming
             * jumps the peak to the current ERLE, a rise re-seeds it from
             * the same, and a watchdog trip zeroes it and disarms. Each of
             * those is excluded by its own state change, not by a threshold. */
            if (prev_active && aec->duty.active &&
                aec->duty.erle_peak < prev_peak) {
                leak_hops++;
                if (aec->duty.erle_peak != prev_peak - aec->duty.erle_leak_db)
                    mismatches++;
            }
        }

        snprintf(msg, sizeof msg,
                 "the watchdog subtracts duty_erle_leak_db itself (%d leak "
                 "hops, %d mismatched)", leak_hops, mismatches);
        CHECK(mismatches == 0, msg);
        snprintf(msg, sizeof msg,
                 "the decay branch was actually exercised (%d leak hops > 0)",
                 leak_hops);
        CHECK(leak_hops > 0, msg);
        test_aec_free(aec);
    }

    /* 8a. Gate stepping, pinned to hold_hops and period_hops. */
    {
        AecDutyGate g;
        int runs[10], i, ok = 1, armed_at = -1;
        memset(&g, 0, sizeof g);
        g.hold_hops = 3;
        g.period_hops = 4;
        g.erle_leak_db = 0.0f;
        aec_duty_reset(&g);
        for (i = 0; i < 6; ++i) {
            aec_duty_end(&g, 5, 1, 10.0f);
            if (g.active && armed_at < 0) armed_at = i;
        }
        CHECK(armed_at == 3, "the gate arms on the hold_hops-th stable estimate after the first sighting");
        aec_duty_reset(&g);
        aec_duty_end(&g, 5, 1, 10.0f);
        aec_duty_end(&g, 5, 1, 10.0f);
        aec_duty_end(&g, 5, 1, 10.0f);
        aec_duty_end(&g, 5, 1, 10.0f);
        CHECK(g.active == 1, "armed after 1 + hold_hops estimates");
        for (i = 0; i < 10; ++i) runs[i] = aec_duty_begin(&g);
        {
            static const int want[10] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0};
            for (i = 0; i < 10; ++i) if (runs[i] != want[i]) ok = 0;
        }
        CHECK(ok, "an armed gate analyses exactly one hop in period_hops");
        aec_duty_end(&g, 6, 1, 10.0f);
        CHECK(g.active == 0, "a moved estimate disarms the gate");
    }

    /* 8b. Ring copy that wraps, at a nonzero offset. */
    {
        float ring[8] = {0}, src[5] = {1, 2, 3, 4, 5}, dst[5] = {0};
        static const float want_ring[8] = {3, 4, 5, 0, 0, 0, 1, 2};
        int i, ok = 1;
        aec_ring_write(ring, 8, 6, src, 5);
        for (i = 0; i < 8; ++i) if (ring[i] != want_ring[i]) ok = 0;
        CHECK(ok, "aec_ring_write wraps the tail to the ring start");
        aec_ring_read(ring, 8, 6, dst, 5);
        ok = 1;
        for (i = 0; i < 5; ++i) if (dst[i] != src[i]) ok = 0;
        CHECK(ok, "aec_ring_read returns the wrapped copy in order");
    }

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
