/* Timer stamps for the audit-profile regression target. Each is substituted through -DAEC_NOW_US=<fn> exactly like a target's own
 * timer, and brought in with -include; a translation unit that does not name one of them does not emit it. Not shipped in the
 * library; test fixtures only. */
#ifndef AEC_TEST_PROFILE_TIMER_FIXTURES_H
#define AEC_TEST_PROFILE_TIMER_FIXTURES_H

#include <stdint.h>

/* Substitute stamp: stands in for the microsecond timer a target whose libc has no POSIX CLOCK_MONOTONIC supplies. Returning a
 * constant is the documented way to keep AEC_STAGE_TIMING on and read zeros, and it is what lets the audit assert that the
 * substituted build links no clock at all. */
static inline uint32_t aec_test_stub_now_us(void) { return 0u; }

/* Counting stamp for the stamp-topology assertion: a strictly increasing microsecond count that advances by one per READ. Each
 * stage window then measures the number of stamps it contains rather than a wall-clock duration, which turns the stamp layout
 * into an exact integer the driver can pin: a stamp that is added, removed or moved between stages changes the tuple, while a
 * machine that is merely fast or slow does not. Each translation unit that calls the stamp (aec.c, aec_array.c) gets its own
 * file-static counter; a single-channel instance runs only aec.c's stamps, so its counter is the one the tuple reads. */
static inline uint32_t aec_test_count_now_us(void) {
    static uint32_t c = 0u;
    return c++;
}

/* Declared, never defined: audit-profile compiles the sources with only -DAEC_NOW_US=aec_test_extern_now_us and looks for the
 * undefined reference, which shows that naming a stamp turns stage timing on by itself. */
uint32_t aec_test_extern_now_us(void);

#endif /* AEC_TEST_PROFILE_TIMER_FIXTURES_H */
