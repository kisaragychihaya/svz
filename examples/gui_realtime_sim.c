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
 * (default 20), SVZ_SIM_SOAK_SEC (0 = single pass; >0 = loop for N seconds of
 * audio in streaming soak mode without buffering full output in RAM),
 * SVZ_SIM_FAST (1 = backpressure-paced fast feed for accelerated soak).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <pthread.h>
#include <sys/resource.h>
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
    size_t target_samples;
    size_t pushed_total;
    size_t block_in_samples;
    int chunk;
    int chunk_ms;
    int fast;
    volatile int done;
} feeder_args_t;

static int feeder_thread_func(void* p) {
    feeder_args_t* a = (feeder_args_t*)p;
    while (a->pushed_total < a->target_samples) {
        if (a->fast) {
            svz_stream_metrics_t m;
            svz_stream_get_metrics(a->stream, &m);
            size_t processed_in = (size_t)m.processed_blocks * a->block_in_samples;
            if (a->pushed_total > processed_in + 3 * a->block_in_samples) {
                sleep_ms(4);
                continue;
            }
        }
        size_t rem_total = a->target_samples - a->pushed_total;
        size_t rem_src   = a->len - a->pos;
        size_t n = (size_t)a->chunk;
        if (n > rem_total) n = rem_total;
        if (n > rem_src)   n = rem_src;
        svz_stream_push_pcm(a->stream, a->pcm + a->pos, n);
        a->pos += n;
        a->pushed_total += n;
        if (a->pos >= a->len) a->pos = 0;
        if (!a->fast) sleep_ms(a->chunk_ms);
    }
    a->done = 1;
    return 0;
}

#ifdef _WIN32
static DWORD WINAPI feeder_win(void* p) { return (DWORD)feeder_thread_func(p); }
#else
static void* feeder_posix(void* p) {
    feeder_thread_func(p);
    return NULL;
}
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

    const char* soak_env = getenv("SVZ_SIM_SOAK_SEC");
    double soak_sec = soak_env ? atof(soak_env) : 0.0;
    const char* fast_env = getenv("SVZ_SIM_FAST");
    int fast_mode = fast_env ? atoi(fast_env) : 0;

    /* Feeder thread at real-time (or backpressure-paced fast) pace. */
    feeder_args_t fa;
    fa.stream = stream;
    fa.pcm    = src;
    fa.len    = (size_t)src_len;
    fa.pos    = 0;
    fa.target_samples = soak_sec > 0.0 ? (size_t)(soak_sec * src_sr) : (size_t)src_len;
    fa.pushed_total = 0;
    fa.block_in_samples = (size_t)(src_sr * 0.302);
    fa.chunk  = (int)(src_sr * chunk_ms / 1000);
    fa.chunk_ms = chunk_ms;
    fa.fast   = fast_mode;
    fa.done   = 0;
#ifdef _WIN32
    HANDLE th = CreateThread(NULL, 0, feeder_win, &fa, 0, NULL);
#else
    pthread_t th;
    if (pthread_create(&th, NULL, feeder_posix, &fa) != 0) {
        fprintf(stderr, "failed to create feeder thread\n");
        return 1;
    }
#endif

    /* Pop loop: buffer to RAM in single-pass mode, or stream-check in soak mode. */
    int soak_mode = soak_sec > 0.0;
    size_t cap = soak_mode ? 4096 : (size_t)(sc.output_sample_rate ? sc.output_sample_rate : 22050) * 600;
    float* out = (float*)malloc(cap * sizeof(float));
    size_t out_len = 0;
    size_t bad_samples = 0, clip_samples = 0;
    float max_abs = 0.0f;
    uint64_t next_log_blocks = 200;
    uint64_t next_swap_blocks = 100;
    double t0 = now_sec();
    double t_active = t0;
    int swapped = 0;
    int idle_ticks = 0;
    while (1) {
        size_t got = 0;
        float* dst = soak_mode ? out : (out + out_len);
        svz_stream_pop_pcm(stream, dst, 4096, &got);
        for (size_t i = 0; i < got; ++i) {
            float v = dst[i];
            if (!isfinite(v)) bad_samples++;
            float av = fabsf(v);
            if (av > max_abs) max_abs = av;
            if (av >= 0.998f) clip_samples++;
        }
        out_len += got;
        if (got > 0 || !fa.done) {
            idle_ticks = 0;
            t_active = now_sec();
        }
        if (soak_mode) {
            svz_stream_metrics_t sm;
            svz_stream_get_metrics(stream, &sm);
            if (sm.processed_blocks >= next_swap_blocks) {
                svz_stream_set_speaker(stream, speaker);
                svz_stream_update_params(stream, &params);
                next_swap_blocks += 500;
            }
            if (sm.processed_blocks >= next_log_blocks) {
#ifdef _WIN32
                PROCESS_MEMORY_COUNTERS pm;
                double ws_mb = 0.0, peak_mb = 0.0;
                if (GetProcessMemoryInfo(GetCurrentProcess(), &pm, sizeof(pm))) {
                    ws_mb = (double)pm.WorkingSetSize / (1024.0 * 1024.0);
                    peak_mb = (double)pm.PeakWorkingSetSize / (1024.0 * 1024.0);
                }
                fprintf(stderr, "[soak] blocks=%llu audio=%.1fs wall=%.1fs avg_rtf=%.3f "
                                "ws=%.1fMB peak=%.1fMB bad=%zu clip=%zu max=%.3f\n",
                        (unsigned long long)sm.processed_blocks,
                        (double)out_len / sc.output_sample_rate, now_sec() - t0,
                        sm.avg_rtf, ws_mb, peak_mb, bad_samples, clip_samples, max_abs);
#elif defined(__linux__)
                struct rusage ru;
                double peak_mb = 0.0;
                if (getrusage(RUSAGE_SELF, &ru) == 0) {
                    peak_mb = (double)ru.ru_maxrss / 1024.0;
                }
                fprintf(stderr, "[soak] blocks=%llu audio=%.1fs wall=%.1fs avg_rtf=%.3f "
                                "peak=%.1fMB bad=%zu clip=%zu max=%.3f\n",
                        (unsigned long long)sm.processed_blocks,
                        (double)out_len / sc.output_sample_rate, now_sec() - t0,
                        sm.avg_rtf, peak_mb, bad_samples, clip_samples, max_abs);
#endif
                next_log_blocks += 200;
            }
        } else if (!swapped && fa.pushed_total > fa.target_samples / 2) {
            svz_stream_set_speaker(stream, speaker);
            svz_stream_update_params(stream, &params);
            swapped = 1;
            fprintf(stderr, "[sim] mid-stream set_speaker + update_params exercised\n");
        }
        if (fa.done && got == 0 && svz_stream_available_samples(stream) == 0) {
            /* Wait up to 500ms for any in-flight worker block to finish. */
            if (++idle_ticks >= 100) break;
        }
        if (!soak_mode && out_len + 4096 > cap) break;  /* safety */
        sleep_ms(soak_mode && fast_mode ? 2 : 5);
    }
    double wall = t_active - t0;

#ifdef _WIN32
    WaitForSingleObject(th, INFINITE);
    CloseHandle(th);
#else
    pthread_join(th, NULL);
#endif

    svz_stream_metrics_t m;
    svz_stream_get_metrics(stream, &m);
    printf("stream metrics: last_infer_ms=%.1f avg_rtf=%.3f algo_latency_ms=%.1f "
           "blocks=%llu underruns=%llu\n",
           m.last_infer_ms, m.avg_rtf, m.algo_latency_ms,
           (unsigned long long)m.processed_blocks, (unsigned long long)m.underrun_count);
    double total_audio = (double)fa.target_samples / src_sr;
    printf("wall=%.2fs audio=%.2fs wall_rtf=%.3f out=%zu samples @%d bad=%zu clip=%zu max=%.4f\n",
           wall, total_audio, wall / total_audio,
           out_len, sc.output_sample_rate, bad_samples, clip_samples, max_abs);

    if (!soak_mode && strcmp(argv[4], "null") != 0 && strcmp(argv[4], "NUL") != 0) {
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
    } else {
        printf("done: soak (bad=%zu clip=%zu max=%.4f)\n", bad_samples, clip_samples, max_abs);
    }

#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS mem;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &mem, sizeof(mem))) {
        printf("peak_working_set=%.1f MB\n", (double)mem.PeakWorkingSetSize / (1024.0 * 1024.0));
    }
#elif defined(__linux__)
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        printf("peak_working_set=%.1f MB\n", (double)ru.ru_maxrss / 1024.0);
    }
#endif

    free(out);
    drwav_free(src, NULL);
    svz_stream_destroy(stream);
    svz_speaker_destroy(speaker);
    svz_engine_destroy(engine);
    return 0;
}
