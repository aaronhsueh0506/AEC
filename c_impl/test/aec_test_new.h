/* aec_test_new.h - audiolib's test/test_pool_new.h helpers plus test_aec_new / test_aec_free: an instance built with the
 * build's lifecycle set (get_mem_size + init in its own block by default, create with HEAP_API=1). */
#ifndef AEC_TEST_NEW_H
#define AEC_TEST_NEW_H

#include "test/test_pool_new.h"
#include "aec.h"

static inline Aec* test_aec_new(const AecConfig* cfg) {
#ifdef AUDIO_HEAP_API
    return aec_create(cfg);
#else
    size_t bytes = aec_get_mem_size(cfg);
    void* m = test_pool_block(bytes);
    return m ? (Aec*)test_pool_keep(m, aec_init(m, bytes, cfg)) : NULL;
#endif
}
/* aec_init() puts the instance at the start of its block, so the default build frees the handle. */
static inline void test_aec_free(Aec* a) {
#ifdef AUDIO_HEAP_API
    aec_destroy(a);
#else
    aec_uninit(a);
    free(a);
#endif
}

#endif
