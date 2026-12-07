/* aec_test_tuning.h -- a public AecConfig together with the internal AecTuning it resolves to, for tests that override tuning
 * (the shadow filter, the high-pass, a retiming constant, the delay ring, ...). Needs the AEC_TESTING hooks (aec_test_hooks.h)
 * and include/internal/ on the include path. A test that never overrides tuning uses aec_config_from_level() and the public calls as a product
 * does. Changing c.sample_rate or c.level after the fact leaves t stale: call aec_tcfg_refresh() (it drops every override). */
#ifndef AEC_TEST_TUNING_H
#define AEC_TEST_TUNING_H

#include "aec_pool_test_util.h"
#include "aec_test_new.h"
#include "aec_test_hooks.h"
#include "aec_tuning.h"

typedef struct AecTestCfg {
    AecConfig c;
    AecTuning t;
} AecTestCfg;

static inline void aec_tcfg_refresh(AecTestCfg* x) {
    aec_testing_tuning_defaults(&x->t, &x->c);
}

static inline void aec_tcfg_from_level(AecTestCfg* x, AecLevel level, int sample_rate) {
    aec_config_from_level(&x->c, level, sample_rate);
    aec_tcfg_refresh(x);
}

static inline size_t aec_tcfg_mem_size(const AecTestCfg* x) {
    return aec_testing_get_mem_size(&x->c, &x->t);
}

static inline Aec* aec_tcfg_init(void* mem, size_t mem_size, const AecTestCfg* x) {
    return aec_testing_init(mem, mem_size, &x->c, &x->t);
}

static inline int aec_tcfg_mem_requirements(const AecTestCfg* x, AecMemReq* out) {
    return aec_testing_get_mem_requirements(&x->c, &x->t, out);
}

/* test_aec_new() for a (cfg, tuning) pair; test_aec_free() ends it. */
static inline Aec* test_aec_testing_new(const AecConfig* cfg, const struct AecTuning* tun) {
#ifdef AUDIO_HEAP_API
    return aec_testing_create(cfg, tun);
#else
    size_t bytes = aec_testing_get_mem_size(cfg, tun);
    void* m = test_pool_block(bytes);
    return m ? (Aec*)test_pool_keep(m, aec_testing_init(m, bytes, cfg, tun)) : NULL;
#endif
}

static inline Aec* aec_tcfg_new(const AecTestCfg* x) {
    return test_aec_testing_new(&x->c, &x->t);
}

/* aec_test_new_aec() for an AecTestCfg: a filled pool, *mem_out receives it (free it) even when the init failed. */
static inline Aec* aec_tcfg_new_aec(const AecTestCfg* x, void** mem_out, int fill) {
    size_t sz = aec_tcfg_mem_size(x);
    void* mem = aec_test_pool_alloc_fill(sz, fill);
    Aec* a = (sz && mem) ? aec_tcfg_init(mem, sz, x) : NULL;
    *mem_out = mem;
    return a;
}

#endif
