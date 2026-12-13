// C ABI implementation: entry points, exception isolation, TLS error strings.
// All internal objects are opaque pointers; no C++ objects cross this boundary.
#include <atomic>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>

#include "backend/device_enumerator.hpp"
#include "backend/manifest_loader.hpp"
#include "dsp/audio_io.hpp"
#include "dsp/resampler.hpp"
#include "pipeline/engine_internal.hpp"
#include "pipeline/offline_pipeline.hpp"
#include "pipeline/realtime_pipeline.hpp"
#include "pipeline/speaker_cache.hpp"
#include "svz_api.h"
#include "utils/logger.hpp"

using namespace svz;

// Opaque handle definitions (§5.1): only pointers cross the ABI.
struct svz_engine_s {
    std::shared_ptr<SvzEngine> impl;
};
struct svz_speaker_s {
    SpeakerData data;
};
struct svz_stream_s {
    std::unique_ptr<RealtimePipeline> impl;
};
struct svz_cancel_token_s {
    CancelToken token;
};

namespace svz {
std::shared_ptr<SvzEngine> engine_from_handle(svz_engine_t e) { return e ? e->impl : nullptr; }
}  // namespace svz

namespace {

template <typename F>
svz_status_t guard(F&& fn) noexcept {
    try {
        return fn();
    } catch (const svz_status_t& s) {
        return s;
    } catch (const std::bad_alloc&) {
        svz::set_last_error("out of memory");
        return SVZ_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        svz::set_last_error(e.what());
        return SVZ_ERR_RUNTIME;
    } catch (...) {
        svz::set_last_error("unknown error");
        return SVZ_ERR_RUNTIME;
    }
}

SvzEngine* raw_engine(svz_engine_t e) {
    if (!e || !e->impl) throw std::runtime_error("invalid engine handle");
    return e->impl.get();
}

SpeakerData* raw_speaker(svz_speaker_t s) {
    if (!s) throw std::runtime_error("invalid speaker handle");
    return &s->data;
}

}  // namespace

// ---------------------------------------------------------------------------
// Basics & device enumeration
// ---------------------------------------------------------------------------
extern "C" uint32_t svz_get_api_version(void) { return SVZ_API_VERSION; }

extern "C" const char* svz_get_last_error(void) { return svz::last_error().c_str(); }

extern "C" void svz_set_log_callback(svz_log_callback_t cb, void* user_data) {
    svz::set_log_callback(cb, user_data);
}

extern "C" svz_status_t svz_enumerate_devices(svz_device_info_t* out_devices,
                                              uint32_t max_count, uint32_t* out_count) {
    return guard([&]() -> svz_status_t {
        if (!out_count) return SVZ_ERR_INVALID_ARG;
        auto devs = svz::enumerate_devices();
        *out_count = (uint32_t)devs.size();
        if (getenv("SVZ_DEBUG_ABI")) {
            std::fprintf(stderr, "[dbg-dll] enumerate: got %zu devices\n", devs.size());
        }
        if (out_devices) {
            uint32_t n = *out_count < max_count ? *out_count : max_count;
            if (getenv("SVZ_DEBUG_ABI")) {
                std::fprintf(stderr, "[dbg-dll] sizeof(device_info)=%zu copying n=%u to %p\n",
                             sizeof(svz_device_info_t), n, (void*)out_devices);
            }
            for (uint32_t i = 0; i < n; ++i) out_devices[i] = devs[i];
            if (getenv("SVZ_DEBUG_ABI")) {
                std::fprintf(stderr, "[dbg-dll] copy done\n");
            }
        }
        if (getenv("SVZ_DEBUG_ABI")) {
            std::fprintf(stderr, "[dbg-dll] enumerate#2 returning\n");
        }
        return SVZ_OK;
    });
}

// ---------------------------------------------------------------------------
// Engine lifecycle
// ---------------------------------------------------------------------------
extern "C" void svz_engine_default_config(svz_engine_config_t* out_cfg) {
    if (!out_cfg) return;
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->struct_size      = sizeof(*out_cfg);
    out_cfg->api_version      = SVZ_API_VERSION;
    out_cfg->backend          = SVZ_BACKEND_AUTO;
    out_cfg->precision        = SVZ_PREC_AUTO;
    out_cfg->device_id        = -1;
    out_cfg->num_cpu_threads  = 0;
    out_cfg->enable_warmup    = 1;
}

extern "C" svz_status_t svz_engine_create(const svz_engine_config_t* cfg,
                                          svz_engine_t* out_engine) {
    return guard([&]() -> svz_status_t {
        if (!cfg || !out_engine) return SVZ_ERR_INVALID_ARG;
        if (cfg->struct_size < sizeof(svz_engine_config_t) || !cfg->model_dir) {
            return SVZ_ERR_INVALID_ARG;
        }
        *out_engine = nullptr;
        const bool dbg = getenv("SVZ_DEBUG_ABI") != nullptr;
        if (dbg) std::fprintf(stderr, "[dbg-dll] engine_create: loading manifest\n");

        auto engine  = std::make_shared<SvzEngine>();
        engine->manifest = svz::load_manifest(cfg->model_dir, /*check_sha256=*/true);
        if (dbg) std::fprintf(stderr, "[dbg-dll] manifest ok, init backend\n");

        EngineConfig ec;
        ec.backend          = cfg->backend;
        ec.device_id        = cfg->device_id;
        ec.num_cpu_threads  = cfg->num_cpu_threads;
        ec.enable_warmup    = cfg->enable_warmup != 0;
        engine->host.init(ec);
        if (dbg) std::fprintf(stderr, "[dbg-dll] backend=%d\n", (int)engine->host.active_backend());

        auto& mf = engine->manifest;
        auto& M  = mf.models;
        auto need = [&](const char* key) -> const ModelEntry& {
            auto it = M.find(key);
            if (it == M.end()) throw std::runtime_error(std::string("manifest missing model: ") + key);
            return it->second;
        };
        auto open = [&](const ModelEntry& e) {
            return engine->host.create_session(mf.model_dir + "/" + e.file);
        };
        engine->sess_spk   = open(need("speaker"));
        engine->sess_cnt   = open(need("content"));
        engine->sess_reg   = open(need("regulator"));
        engine->sess_reg_p = open(need("regulator_prompt"));
        engine->sess_dit   = open(need("dit"));
        engine->sess_voc   = open(need("vocoder"));
        auto it_r = M.find("rmvpe");
        if (it_r != M.end()) engine->sess_rmvpe = open(it_r->second);

        SVZ_LOG_INFO("engine ready: profile=%s backend=%d", mf.profile.c_str(),
                     (int)engine->active_backend());

        auto* h     = new svz_engine_s();
        h->impl     = engine;
        *out_engine = h;
        return SVZ_OK;
    });
}

extern "C" void svz_engine_destroy(svz_engine_t engine) {
    if (!engine) return;
    delete engine;
}

extern "C" svz_backend_t svz_engine_get_active_backend(svz_engine_t engine) {
    if (!engine || !engine->impl) return SVZ_BACKEND_CPU;
    return engine->impl->active_backend();
}

// ---------------------------------------------------------------------------
// Speaker extraction & cache
// ---------------------------------------------------------------------------
extern "C" svz_status_t svz_speaker_create_from_pcm(svz_engine_t engine, const float* pcm_mono,
                                                    size_t num_samples, int32_t sample_rate,
                                                    svz_speaker_t* out_speaker) {
    return guard([&]() -> svz_status_t {
        if (!out_speaker || !pcm_mono || num_samples == 0 || sample_rate <= 0) {
            return SVZ_ERR_INVALID_ARG;
        }
        *out_speaker = nullptr;
        auto* e = raw_engine(engine);
        auto* h = new svz_speaker_s();
        h->data = svz::build_speaker(*e, pcm_mono, num_samples, sample_rate);
        *out_speaker = h;
        return SVZ_OK;
    });
}

extern "C" svz_status_t svz_speaker_create_from_file(svz_engine_t engine,
                                                     const char* audio_path_utf8,
                                                     svz_speaker_t* out_speaker) {
    return guard([&]() -> svz_status_t {
        if (!audio_path_utf8 || !out_speaker) return SVZ_ERR_INVALID_ARG;
        *out_speaker = nullptr;
        auto* e = raw_engine(engine);
        WavData wav = svz::load_wav_mono(audio_path_utf8);
        auto* h = new svz_speaker_s();
        h->data = svz::build_speaker(*e, wav.samples.data(), wav.samples.size(),
                                     wav.sample_rate);
        *out_speaker = h;
        return SVZ_OK;
    });
}

extern "C" svz_status_t svz_speaker_save_cache(svz_speaker_t speaker,
                                               const char* cache_path_utf8) {
    return guard([&]() -> svz_status_t {
        if (!cache_path_utf8) return SVZ_ERR_INVALID_ARG;
        svz::speaker_save(*raw_speaker(speaker), cache_path_utf8);
        return SVZ_OK;
    });
}

extern "C" svz_status_t svz_speaker_load_cache(svz_engine_t engine,
                                               const char* cache_path_utf8,
                                               svz_speaker_t* out_speaker) {
    return guard([&]() -> svz_status_t {
        if (!cache_path_utf8 || !out_speaker) return SVZ_ERR_INVALID_ARG;
        *out_speaker = nullptr;
        auto* e = raw_engine(engine);
        auto* h = new svz_speaker_s();
        h->data = svz::speaker_load(cache_path_utf8, e->manifest.profile);
        *out_speaker = h;
        return SVZ_OK;
    });
}

extern "C" void svz_speaker_destroy(svz_speaker_t speaker) { delete speaker; }

// ---------------------------------------------------------------------------
// Realtime streaming (milestone M3)
// ---------------------------------------------------------------------------
extern "C" void svz_stream_default_config(svz_stream_config_t* out_cfg) {
    if (!out_cfg) return;
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->struct_size        = sizeof(*out_cfg);
    out_cfg->input_sample_rate  = 48000;
    out_cfg->output_sample_rate = 48000;
    out_cfg->block_ms           = 120;
    out_cfg->lookahead_ms       = 60;
    out_cfg->sola_search_ms     = 20;
}

extern "C" void svz_vc_default_params(svz_vc_params_t* out_params) {
    if (!out_params) return;
    std::memset(out_params, 0, sizeof(*out_params));
    out_params->struct_size            = sizeof(*out_params);
    out_params->diffusion_steps        = 8;
    out_params->cfg_rate               = 0.7f;
    out_params->pitch_shift_semitones  = 0.0f;
    out_params->silence_threshold_db   = -55.0f;
    out_params->dry_wet_mix            = 1.0f;
    out_params->bypass                 = 0;
}

namespace {
StreamParams to_stream_params(const svz_vc_params_t& p) {
    StreamParams sp;
    sp.diffusion_steps      = p.diffusion_steps;
    sp.cfg_rate             = p.cfg_rate;
    sp.silence_threshold_db = p.silence_threshold_db;
    sp.bypass               = p.bypass;
    if (p.pitch_shift_semitones != 0.0f) {
        SVZ_LOG_WARN("pitch_shift_semitones is not supported by realtime_v1 (rmvpe=null); ignored");
    }
    if (p.dry_wet_mix != 1.0f) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            SVZ_LOG_WARN("dry_wet_mix != 1.0 not implemented yet in streaming; ignored");
        }
    }
    return sp;
}
}  // namespace

extern "C" svz_status_t svz_stream_create(svz_engine_t engine, svz_speaker_t speaker,
                                          const svz_stream_config_t* cfg,
                                          const svz_vc_params_t* params,
                                          svz_stream_t* out_stream) {
    return guard([&]() -> svz_status_t {
        if (!cfg || !out_stream) return SVZ_ERR_INVALID_ARG;
        *out_stream = nullptr;
        auto* e = raw_engine(engine);
        auto* s = raw_speaker(speaker);

        svz_vc_params_t vp;
        svz_vc_default_params(&vp);
        if (params) {
            if (params->struct_size > sizeof(vp)) return SVZ_ERR_VERSION_MISMATCH;
            std::memcpy(&vp, params, std::min((size_t)params->struct_size, sizeof(vp)));
        }

        auto spk = std::make_shared<const SpeakerData>(*s);  // copy: handle may die
        auto* h    = new svz_stream_s();
        h->impl    = std::make_unique<RealtimePipeline>(*e, std::move(spk), *cfg,
                                                        to_stream_params(vp));
        *out_stream = h;
        return SVZ_OK;
    });
}

extern "C" svz_status_t svz_stream_set_speaker(svz_stream_t stream, svz_speaker_t speaker) {
    return guard([&]() -> svz_status_t {
        if (!stream || !stream->impl || !speaker) return SVZ_ERR_INVALID_ARG;
        stream->impl->set_speaker(std::make_shared<const SpeakerData>(speaker->data));
        return SVZ_OK;
    });
}

extern "C" svz_status_t svz_stream_update_params(svz_stream_t stream,
                                                 const svz_vc_params_t* params) {
    return guard([&]() -> svz_status_t {
        if (!stream || !stream->impl || !params) return SVZ_ERR_INVALID_ARG;
        if (params->struct_size > sizeof(svz_vc_params_t)) return SVZ_ERR_VERSION_MISMATCH;
        svz_vc_params_t vp;
        std::memcpy(&vp, params, std::min((size_t)params->struct_size, sizeof(vp)));
        stream->impl->update_params(to_stream_params(vp));
        return SVZ_OK;
    });
}

extern "C" svz_status_t svz_stream_push_pcm(svz_stream_t stream, const float* pcm,
                                            size_t num_samples) {
    return guard([&]() -> svz_status_t {
        if (!stream || !stream->impl) return SVZ_ERR_INVALID_ARG;
        return stream->impl->push(pcm, num_samples);
    });
}

extern "C" size_t svz_stream_available_samples(svz_stream_t stream) {
    if (!stream || !stream->impl) return 0;
    return stream->impl->available();
}

extern "C" svz_status_t svz_stream_pop_pcm(svz_stream_t stream, float* out_pcm,
                                           size_t max_samples, size_t* out_read) {
    return guard([&]() -> svz_status_t {
        if (!stream || !stream->impl) return SVZ_ERR_INVALID_ARG;
        return stream->impl->pop(out_pcm, max_samples, out_read);
    });
}

extern "C" svz_status_t svz_stream_reset(svz_stream_t stream) {
    return guard([&]() -> svz_status_t {
        if (!stream || !stream->impl) return SVZ_ERR_INVALID_ARG;
        stream->impl->reset();
        return SVZ_OK;
    });
}

extern "C" svz_status_t svz_stream_get_metrics(svz_stream_t stream,
                                               svz_stream_metrics_t* out_metrics) {
    return guard([&]() -> svz_status_t {
        if (!stream || !stream->impl || !out_metrics) return SVZ_ERR_INVALID_ARG;
        StreamMetrics m  = stream->impl->metrics();
        out_metrics->struct_size        = sizeof(*out_metrics);
        out_metrics->last_infer_ms      = m.last_infer_ms;
        out_metrics->avg_rtf            = m.avg_rtf;
        out_metrics->algo_latency_ms    = m.algo_latency_ms;
        out_metrics->processed_blocks   = m.processed_blocks;
        out_metrics->underrun_count     = m.underrun_count;
        return SVZ_OK;
    });
}

extern "C" void svz_stream_destroy(svz_stream_t s) { delete s; }

// ---------------------------------------------------------------------------
// Cancel token & offline conversion
// ---------------------------------------------------------------------------
extern "C" svz_status_t svz_cancel_token_create(svz_cancel_token_t* out_token) {
    if (!out_token) return SVZ_ERR_INVALID_ARG;
    *out_token = new svz_cancel_token_s();
    return SVZ_OK;
}

extern "C" void svz_cancel_token_cancel(svz_cancel_token_t token) {
    if (token) token->token.cancelled.store(true);
}

extern "C" void svz_cancel_token_destroy(svz_cancel_token_t token) { delete token; }

extern "C" svz_status_t svz_offline_convert_file(svz_engine_t engine, svz_speaker_t speaker,
                                                 const char* input_path_utf8,
                                                 const char* output_path_utf8,
                                                 const svz_vc_params_t* params,
                                                 svz_progress_callback_t progress_cb,
                                                 void* user_data,
                                                 svz_cancel_token_t cancel_token) {
    return guard([&]() -> svz_status_t {
        if (!input_path_utf8 || !output_path_utf8) return SVZ_ERR_INVALID_ARG;
        auto* e = raw_engine(engine);
        auto* s = raw_speaker(speaker);

        svz_vc_params_t p;
        svz_vc_default_params(&p);
        if (params) {
            if (params->struct_size > sizeof(p)) return SVZ_ERR_VERSION_MISMATCH;
            std::memcpy(&p, params, std::min((size_t)params->struct_size, sizeof(p)));
        }
        return svz::offline_convert_file(*e, *s, input_path_utf8, output_path_utf8, p,
                                         progress_cb, user_data,
                                         cancel_token ? &cancel_token->token : nullptr);
    });
}
