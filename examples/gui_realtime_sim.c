/*
 * gui_realtime_sim.c — Milestone M3 realtime streaming simulation (pure C).
 *
 *   gui_realtime_sim <model_dir> <source.wav> <target.wav> <output.wav> [backend_num]
 *
 * Mimics the egoist/mygo GUI audio path: a "capture" thread pushes source WAV
 * data at real-time pace (20 ms chunks), while the main thread pops converted
 * PCM at the same pace and writes it to <output.wav>. Mid-stream it exercises
 * svz_stream_set_speaker / svz_stream_update_params (same values — output must
 * stay identical to the reference). Prints stream metrics and peak RSS.
 *
 * Env overrides: SVZ_SIM_OUT_SR (default = source rate), SVZ_SIM_CHUNK_MS
 * (default 20).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <unistd.h>
#endif

#include "svz_api.h"

/* dr_wav (vendored, C) for WAV read/write in this example. */
#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"

static void on_log(svz_log_level_t level, const char* msg, void* ud) {
    (void)ud;
    const char* tag = level == SVZ_LOG_INFO ? "info" : level == SVZ_LOG_WARN ? "warn"
                    : level == SVZ_LOG_TRACE ? "trace" : "error";
    fprintf(stderr, "[svz:%s] %s\n", tag, msg);
}

static void sleep_ms(int ms) {
#ifdef _WIN32
    Sleep((DWORD)ms);
#else
    usleep((useconds_t)ms * 1000);
#endif
}

static double now_sec(void) {
    struct timespec ts;
#if defined(CLOCK_MONOTONIC)
    clock_gettime(CLOCK_MONOTONIC, &ts);
#else
    timespec_get(&ts, TIME_UTC);
#endif
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    svz_stream_t stream;
    const float* pcm;   /* source samples */
    size_t len;
    size_t pos;
    int chunk;
} feeder_args_t;

static int feeder_thread_func(void* p) {
    feeder_args_t* a = (feeder_args_t*)p;
    while (a->pos < a->len) {
        size_t n = (size_t)a->chunk;
        if (a->pos + n > a->len) n = a->len - a->pos;
        svz_stream_push_pcm(a->stream, a->pcm + a->pos, n);
        a->pos += n;
        sleep_ms(20);
    }
    return 0;
}

#ifdef _WIN32
static DWORD WINAPI feeder_win(void* p) { return (DWORD)feeder_thread_func(p); }
#endif

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <model_dir> <source.wav> <target.wav> <output.wav> [backend_num]\n",
                argv[0]);
        return 2;
    }
    svz_set_log_callback(on_log, NULL);

    unsigned int src_sr = 0, src_ch = 0;
    drwav_uint64 src_len = 0;
    float* src = drwav_open_file_and_read_pcm_frames_f32(argv[2], &src_ch, &src_sr, &src_len, NULL);
    if (!src) {
        fprintf(stderr, "failed to read source wav: %s\n", argv[2]);
        return 1;
    }
    if (src_ch != 1) {
        fprintf(stderr, "source wav must be mono, got %u channels\n", src_ch);
        return 1;
    }

    svz_engine_config_t cfg;
    svz_engine_default_config(&cfg);
    cfg.model_dir = argv[1];
    if (argc > 5) cfg.backend = (svz_backend_t)atoi(argv[5]);

    svz_engine_t engine = NULL;
    svz_status_t st = svz_engine_create(&cfg, &engine);
    if (st != SVZ_OK) {
        fprintf(stderr, "engine_create failed: %s\n", svz_get_last_error());
        return 1;
    }
    printf("engine backend: %d\n", (int)svz_engine_get_active_backend(engine));

    svz_speaker_t speaker = NULL;
    st = svz_speaker_create_from_file(engine, argv[3], &speaker);
    if (st != SVZ_OK) {
        fprintf(stderr, "speaker_create failed: %s\n", svz_get_last_error());
        return 1;
    }

    svz_stream_config_t sc;
    svz_stream_default_config(&sc);
    sc.input_sample_rate  = (int32_t)src_sr;
    const char* out_sr_env = getenv("SVZ_SIM_OUT_SR");
    sc.output_sample_rate = out_sr_env ? atoi(out_sr_env) : (int32_t)src_sr;
    const char* chunk_env = getenv("SVZ_SIM_CHUNK_MS");
    int chunk_ms = chunk_env ? atoi(chunk_env) : 20;

    svz_vc_params_t params;
    svz_vc_default_params(&params);

    svz_stream_t stream = NULL;
    st = svz_stream_create(engine, speaker, &sc, &params, &stream);
    if (st != SVZ_OK) {
        fprintf(stderr, "stream_create failed: %s\n", svz_get_last_error());
        return 1;
    }

    /* Feeder thread at real-time pace. */
    feeder_args_t fa;
    fa.stream = stream;
    fa.pcm    = src;
    fa.len    = (size_t)src_len;
    fa.pos    = 0;
    fa.chunk  = (int)(src_sr * chunk_ms / 1000);
#ifdef _WIN32
    HANDLE th = CreateThread(NULL, 0, feeder_win, &fa, 0, NULL);
#else
    pthread_t th;  /* fallback unused on Windows builds */
    (void)th;
#endif

    /* Pop loop at the same pace. */
    size_t cap = (size_t)(sc.output_sample_rate ? sc.output_sample_rate : 22050) * 600;
    float* out = (float*)malloc(cap * sizeof(float));
    size_t out_len = 0;
    double t0 = now_sec();
    int swapped = 0;
    while (1) {
        size_t got = 0;
        svz_stream_pop_pcm(stream, out + out_len, 4096, &got);
        out_len += got;
        if (!swapped && fa.pos > fa.len / 2) {
            svz_stream_set_speaker(stream, speaker);
            svz_stream_update_params(stream, &params);
            swapped = 1;
            fprintf(stderr, "[sim] mid-stream set_speaker + update_params exercised\n");
        }
        if (fa.pos >= fa.len && got == 0) {
            /* Source fully fed and output drained: done. */
            if (svz_stream_available_samples(stream) == 0) break;
        }
        if (out_len + 4096 > cap) break;  /* safety */
        sleep_ms(5);
    }
    double wall = now_sec() - t0;

#ifdef _WIN32
    WaitForSingleObject(th, INFINITE);
    CloseHandle(th);
#endif

    svz_stream_metrics_t m;
    svz_stream_get_metrics(stream, &m);
    printf("stream metrics: last_infer_ms=%.1f avg_rtf=%.3f algo_latency_ms=%.1f "
           "blocks=%llu underruns=%llu\n",
           m.last_infer_ms, m.avg_rtf, m.algo_latency_ms,
           (unsigned long long)m.processed_blocks, (unsigned long long)m.underrun_count);
    printf("wall=%.2fs audio=%.2fs wall_rtf=%.3f out=%zu samples @%d\n",
           wall, (double)src_len / src_sr, wall / ((double)src_len / src_sr),
           out_len, sc.output_sample_rate);

    drwav wav;
    drwav_data_format fmt;
    fmt.container     = drwav_container_riff;
    fmt.format        = DR_WAVE_FORMAT_IEEE_FLOAT;
    fmt.channels      = 1;
    fmt.sampleRate    = (drwav_uint32)(sc.output_sample_rate ? sc.output_sample_rate : (int32_t)src_sr);
    fmt.bitsPerSample = 32;
    if (!drwav_init_file_write(&wav, argv[4], &fmt, NULL)) {
        fprintf(stderr, "failed to open output wav\n");
        return 1;
    }
    drwav_write_pcm_frames(&wav, out_len, out);
    drwav_uninit(&wav);
    printf("done: %s\n", argv[4]);

#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS mem;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &mem, sizeof(mem))) {
        printf("peak_working_set=%.1f MB\n", (double)mem.PeakWorkingSetSize / (1024.0 * 1024.0));
    }
#endif

    free(out);
    drwav_free(src, NULL);
    svz_stream_destroy(stream);
    svz_speaker_destroy(speaker);
    svz_engine_destroy(engine);
    return 0;
}
