/*
 * cli_offline_demo.c — Milestone M2 offline conversion demo (pure C).
 *
 *   cli_offline_demo <model_dir> <source.wav> <target_ref.wav> <output.wav> [cache.svzspk] [backend_num]
 *
 * Exercises: device enumeration, engine create, speaker extraction,
 * .svzspk cache round-trip, offline file conversion with progress.
 * backend_num: 0=auto 1=dml 2=cuda 5=openvino 6=cpu (default 0).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "svz_api.h"

static void on_log(svz_log_level_t level, const char* msg, void* ud) {
    (void)ud;
    const char* tag = level == SVZ_LOG_INFO ? "info" : level == SVZ_LOG_WARN ? "warn"
                    : level == SVZ_LOG_TRACE ? "trace" : "error";
    fprintf(stderr, "[svz:%s] %s\n", tag, msg);
}

static void on_progress(float p, const char* stage, void* ud) {
    (void)ud;
    fprintf(stderr, "\r  progress: %5.1f%%  (%s)", p * 100.0, stage);
    fflush(stderr);
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <model_dir> <source.wav> <target_ref.wav> <output.wav> [cache.svzspk] [backend_num]\n",
                argv[0]);
        return 2;
    }
    svz_set_log_callback(on_log, NULL);

    /* Devices */
    uint32_t count = 0;
    svz_status_t st0 = svz_enumerate_devices(NULL, 0, &count);
    if (count > 0) {
        svz_device_info_t* devs = (svz_device_info_t*)calloc(count, sizeof(svz_device_info_t));
        svz_status_t st2 = svz_enumerate_devices(devs, count, &count);
        if (devs && st2 == SVZ_OK) {
            fprintf(stderr, "devices:\n");
            for (uint32_t i = 0; i < count; ++i) {
                printf("  [%d] %s (vendor=0x%04x vram=%lluMB %s)\n", devs[i].device_id,
                       devs[i].name, devs[i].vendor_id,
                       (unsigned long long)(devs[i].dedicated_vram_bytes >> 20),
                       devs[i].is_integrated ? "integrated" : "discrete");
            }
        }
        free(devs);
    }

    /* Engine */
    svz_engine_config_t cfg;
    svz_engine_default_config(&cfg);
    cfg.model_dir = argv[1];
    if (argc > 6) cfg.backend = (svz_backend_t)atoi(argv[6]);
    svz_engine_t engine = NULL;
    svz_status_t st = svz_engine_create(&cfg, &engine);
    if (st != SVZ_OK) {
        fprintf(stderr, "engine_create failed: %s\n", svz_get_last_error());
        return 1;
    }
    printf("engine backend: %d\n", (int)svz_engine_get_active_backend(engine));

    /* Speaker */
    svz_speaker_t speaker = NULL;
    st = svz_speaker_create_from_file(engine, argv[3], &speaker);
    if (st != SVZ_OK) {
        fprintf(stderr, "speaker_create failed: %s\n", svz_get_last_error());
        svz_engine_destroy(engine);
        return 1;
    }
    if (argc > 5) {
        if (svz_speaker_save_cache(speaker, argv[5]) == SVZ_OK) {
            printf("speaker cache saved: %s\n", argv[5]);
            svz_speaker_destroy(speaker);
            st = svz_speaker_load_cache(engine, argv[5], &speaker);
            if (st != SVZ_OK) {
                fprintf(stderr, "speaker_load_cache failed: %s\n", svz_get_last_error());
                svz_engine_destroy(engine);
                return 1;
            }
            printf("speaker cache reloaded\n");
        }
    }

    /* Convert */
    svz_vc_params_t params;
    svz_vc_default_params(&params);

    svz_cancel_token_t token = NULL;
    svz_cancel_token_create(&token);

    printf("converting %s -> %s\n", argv[2], argv[4]);
    st = svz_offline_convert_file(engine, speaker, argv[2], argv[4], &params, on_progress,
                                  NULL, token);
    fprintf(stderr, "\n");
    if (st != SVZ_OK) {
        fprintf(stderr, "convert failed: %s\n", svz_get_last_error());
    } else {
        printf("done: %s\n", argv[4]);
    }

    svz_cancel_token_destroy(token);
    svz_speaker_destroy(speaker);
    svz_engine_destroy(engine);
    return st == SVZ_OK ? 0 : 1;
}
