/*
 * test_c_abi_lifecycle.c — light-weight ABI checks that need no model files:
 * version, default configs, device enumeration, cancel token, error strings,
 * invalid-handle safety.
 */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "svz_api.h"

int main(void) {
    /* version + error string */
    assert(svz_get_api_version() == SVZ_API_VERSION);
    assert(svz_get_last_error() != NULL);

    /* default configs are sane */
    svz_engine_config_t ec;
    svz_engine_default_config(&ec);
    assert(ec.struct_size == sizeof(ec));
    assert(ec.backend == SVZ_BACKEND_AUTO);
    assert(ec.device_id == -1);

    svz_stream_config_t sc;
    svz_stream_default_config(&sc);
    assert(sc.block_ms > 0 && sc.sola_search_ms > 0);

    svz_vc_params_t vp;
    svz_vc_default_params(&vp);
    assert(vp.diffusion_steps > 0);
    assert(vp.dry_wet_mix == 1.0f);

    /* devices: enumeration must succeed and report a sane count */
    uint32_t count = 0xdeadbeef;
    assert(svz_enumerate_devices(NULL, 0, &count) == SVZ_OK);
    if (count > 0) {
        svz_device_info_t* devs = (svz_device_info_t*)calloc(count, sizeof(*devs));
        uint32_t got = 0;
        assert(svz_enumerate_devices(devs, count, &got) == SVZ_OK);
        assert(got == count);
        for (uint32_t i = 0; i < got; ++i) {
            assert(devs[i].struct_size == sizeof(svz_device_info_t));
            assert(strlen(devs[i].name) > 0);
        }
        free(devs);
    }

    /* cancel token round trip */
    svz_cancel_token_t tok = NULL;
    assert(svz_cancel_token_create(&tok) == SVZ_OK);
    svz_cancel_token_cancel(tok);
    svz_cancel_token_destroy(tok);

    /* invalid args are rejected without crashing */
    assert(svz_engine_create(NULL, NULL) == SVZ_ERR_INVALID_ARG);
    svz_engine_t e = NULL;
    svz_engine_config_t bad;
    svz_engine_default_config(&bad);
    bad.model_dir = NULL;
    assert(svz_engine_create(&bad, &e) == SVZ_ERR_INVALID_ARG);
    assert(e == NULL);

    /* null handles are safe */
    svz_engine_destroy(NULL);
    svz_speaker_destroy(NULL);
    svz_stream_destroy(NULL);
    svz_cancel_token_cancel(NULL);
    svz_cancel_token_destroy(NULL);

    printf("C ABI LIFECYCLE TESTS PASSED\n");
    return 0;
}
