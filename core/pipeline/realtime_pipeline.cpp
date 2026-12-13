#include "realtime_pipeline.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#include <soxr.h>

#include "dsp/audio_fx.hpp"
#include "dsp/stft.hpp"
#include "utils/logger.hpp"

namespace svz {

// Stateful streaming resampler (RAII over soxr), for per-block use where the
// one-shot resample() would introduce chunk-boundary artifacts.
struct SoxrStream {
    soxr_t h = nullptr;
    SoxrStream(double in_rate, double out_rate) {
        soxr_error_t err  = nullptr;
        soxr_io_spec_t io  = soxr_io_spec(SOXR_FLOAT32_I, SOXR_FLOAT32_I);
        soxr_quality_spec_t q = soxr_quality_spec(SOXR_HQ, 0);
        h = soxr_create(in_rate, out_rate, 1, &err, &io, &q, nullptr);
        if (!h) {
            throw std::runtime_error(std::string("soxr_create failed: ") +
                                     (err ? soxr_strerror(err) : "unknown"));
        }
    }
    ~SoxrStream() { if (h) soxr_delete(h); }
    SoxrStream(const SoxrStream&)            = delete;
    SoxrStream& operator=(const SoxrStream&) = delete;

    size_t process(const float* in, size_t n_in, float* out, size_t n_out) {
        size_t idone = 0, odone = 0;
        soxr_process(h, in, n_in, &idone, out, n_out, &odone);
        return odone;
    }
    void reset() { soxr_clear(h); }
};

float db_to_amp(float db) { return std::pow(10.0f, db / 20.0f); }

RealtimePipeline::RealtimePipeline(SvzEngine& engine,
                                   std::shared_ptr<const SpeakerData> speaker,
                                   const svz_stream_config_t& cfg,
                                   const StreamParams& params)
    : engine_(engine),
      speaker_(std::move(speaker)),
      in_ring_(8 * 16384),
      out_ring_(8 * 32768),
      rng_(42) {
    params_.store(params);

    auto& mf = engine_.manifest;
    if (mf.profile != "realtime_v1") {
        throw std::runtime_error("realtime streaming requires the realtime_v1 profile, got: " +
                                 mf.profile);
    }
    sr_          = mf.sample_rate;
    sr_c_        = mf.content_sample_rate;
    n_mels_      = mf.n_mels;
    prompt_frames_    = mf.prompt_frames;
    chunk_frames_     = mf.chunk_frames;
    context_frames_   = mf.context_frames;
    total_dit_frames_ = mf.total_dit_frames;
    content_wav_len_  = mf.content_wav_len;
    stream_c_frames_  = mf.stream_content_frames;
    const int hop     = mf.hop_size;

    // Static graph shapes govern block/lookahead; cfg block_ms/lookahead_ms are
    // latency-display hints only (see header note).
    block22_         = chunk_frames_ * hop;                       // 6656
    tail22_          = lookahead_frames_ * hop;                   // 2048
    block16k_        = (int)std::lround((double)block22_ * sr_c_ / sr_);
    tail16k_         = (int)std::lround((double)tail22_ * sr_c_ / sr_);
    sola_overlap_    = 4 * (sr_ / 50);                            // 1764 (~80ms)
    sola_search_     = sr_ / 50;                                  // 441 (~20ms)
    if (cfg.struct_size >= sizeof(svz_stream_config_t) && cfg.sola_search_ms > 0) {
        int want = (int)std::lround(cfg.sola_search_ms * sr_ / 1000.0);
        sola_search_ = std::max(128, std::min(want, 4 * sr_ / 50));
    }

    in_sr_  = cfg.input_sample_rate > 0 ? cfg.input_sample_rate : 48000;
    out_sr_ = cfg.output_sample_rate > 0 ? cfg.output_sample_rate : sr_;

    // Feed the streaming resampler in ~20ms chunks for low latency and minimal tail loss.
    in_chunk_  = std::max(64, in_sr_ / 50);
    block_out_ = (int)std::ceil((double)block22_ * out_sr_ / sr_) + 8;

    // Validate speaker dims against this manifest.
    validate_speaker(*speaker_);

    hist16k_.assign((size_t)content_wav_len_, 0.0f);
    sola_buf_.assign((size_t)sola_overlap_, 0.0f);
    in_resampler_      = std::make_unique<SoxrStream>((double)in_sr_, (double)sr_c_);
    out_resampler_     = std::make_unique<SoxrStream>((double)sr_, (double)out_sr_);
    bypass_resampler_  = std::make_unique<SoxrStream>((double)sr_c_, (double)out_sr_);

    {
        std::lock_guard<std::mutex> lk(metrics_mtx_);
        metrics_.algo_latency_ms =
            (float)((double)(block22_ + tail22_) * 1000.0 / sr_) +
            (float)((double)sola_overlap_ * 1000.0 / sr_);
    }

    SVZ_LOG_INFO("realtime pipeline ready: profile=%s block=%d(22k) tail=%d sola=%d/%d in_sr=%d out_sr=%d",
                 mf.profile.c_str(), block22_, tail22_, sola_overlap_, sola_search_, in_sr_, out_sr_);

    worker_ = std::thread([this] { worker_loop(); });
}

RealtimePipeline::~RealtimePipeline() {
    stop_.store(true);
    if (worker_.joinable()) worker_.join();
}

void RealtimePipeline::validate_speaker(const SpeakerData& spk) {
    if (spk.profile != engine_.manifest.profile) {
        throw std::runtime_error("speaker profile mismatch: " + spk.profile + " != " +
                                 engine_.manifest.profile);
    }
    if ((int)spk.style_emb.size() != 192 ||
        (int)spk.prompt_cond.size() != prompt_frames_ * 384 ||
        (int)spk.prompt_x.size() != n_mels_ * total_dit_frames_) {
        throw std::runtime_error("speaker feature dims do not match realtime_v1 manifest");
    }
}

svz_status_t RealtimePipeline::push(const float* pcm, size_t num_samples) {
    if (!pcm && num_samples > 0) return SVZ_ERR_INVALID_ARG;
    if (num_samples > 0) in_ring_.write(pcm, num_samples);
    return SVZ_OK;
}

size_t RealtimePipeline::available() const { return out_ring_.available_read(); }

svz_status_t RealtimePipeline::pop(float* out_pcm, size_t max_samples, size_t* out_read) {
    if (!out_pcm && max_samples > 0) return SVZ_ERR_INVALID_ARG;
    size_t n = out_ring_.read(out_pcm, max_samples);
    if (out_read) *out_read = n;
    return SVZ_OK;
}

void RealtimePipeline::set_speaker(std::shared_ptr<const SpeakerData> speaker) {
    validate_speaker(*speaker);
    std::lock_guard<std::mutex> lk(speaker_mtx_);
    speaker_ = std::move(speaker);
}

void RealtimePipeline::update_params(const StreamParams& p) {
    StreamParams c = p;
    c.diffusion_steps = std::max(1, std::min(c.diffusion_steps, 32));
    c.cfg_rate        = std::max(0.0f, std::min(c.cfg_rate, 4.0f));
    params_.store(c);
}

void RealtimePipeline::reset() {
    in_ring_.clear();
    out_ring_.clear();
    stage16k_.clear();
    std::fill(hist16k_.begin(), hist16k_.end(), 0.0f);
    hist_head_ = 0;
    sola_buf_.assign((size_t)sola_overlap_, 0.0f);
    rng_.seed(42);
    in_resampler_->reset();
    out_resampler_->reset();
    bypass_resampler_->reset();
    std::lock_guard<std::mutex> lk(metrics_mtx_);
    metrics_ = StreamMetrics{};
    metrics_.algo_latency_ms =
        (float)((double)(block22_ + tail22_) * 1000.0 / sr_) +
        (float)((double)sola_overlap_ * 1000.0 / sr_);
}

StreamMetrics RealtimePipeline::metrics() const {
    std::lock_guard<std::mutex> lk(metrics_mtx_);
    return metrics_;
}

void RealtimePipeline::worker_loop() {
    const size_t need16 = (size_t)(block16k_ + tail16k_);
    const size_t stage_cap = (size_t)std::ceil((double)in_chunk_ * sr_c_ / in_sr_) + 64;
    while (!stop_.load(std::memory_order_relaxed)) {
        if (in_ring_.available_read() < (size_t)in_chunk_) {
            {
                std::lock_guard<std::mutex> lk(metrics_mtx_);
                metrics_.underrun_count++;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            continue;
        }
        while (in_ring_.available_read() >= (size_t)in_chunk_) {
            std::vector<float> inbuf((size_t)in_chunk_);
            size_t got = in_ring_.read(inbuf.data(), inbuf.size());
            if (got == 0) break;
            inbuf.resize(got);

            // Input-rate -> 16k into the staging deque.
            std::vector<float> stage_out(stage_cap, 0.0f);
            size_t produced = in_resampler_->process(inbuf.data(), inbuf.size(),
                                                     stage_out.data(), stage_out.size());
            stage16k_.insert(stage16k_.end(), stage_out.begin(), stage_out.begin() + produced);
        }

        while (stage16k_.size() >= need16) {
            process_block();
        }
    }
}

void RealtimePipeline::emit_output(const std::vector<float>& wav22) {
    if (out_sr_ == sr_) {
        out_ring_.write(wav22.data(), wav22.size());
        return;
    }
    std::vector<float> outbuf((size_t)block_out_ + 64, 0.0f);
    size_t produced = out_resampler_->process(wav22.data(), wav22.size(),
                                              outbuf.data(), outbuf.size());
    for (size_t i = 0; i < produced; ++i) {
        outbuf[i] = std::max(-0.999f, std::min(outbuf[i], 0.999f));
    }
    out_ring_.write(outbuf.data(), produced);
}

void RealtimePipeline::process_block() {
    const size_t need16 = (size_t)(block16k_ + tail16k_);
    auto t0 = std::chrono::steady_clock::now();
    static const char* dump_prefix = getenv("SVZ_RT_DUMP_PREFIX");

    // Consume block16k_ new samples into hist16k_, leaving tail16k_ lookahead
    // at the front of stage16k_ for the current block (and next block's step).
    for (size_t i = 0; i < (size_t)block16k_; ++i) {
        hist16k_[hist_head_] = stage16k_.front();
        stage16k_.pop_front();
        hist_head_ = (hist_head_ + 1) % hist16k_.size();
    }
    // Logical window: oldest (content_wav_len_ - tail16k_) from hist16k_,
    // followed by tail16k_ lookahead samples from stage16k_.
    const size_t hist_keep = (size_t)(content_wav_len_ - tail16k_);
    const size_t hist_skip = hist16k_.size() - hist_keep;
    std::vector<float> win((size_t)content_wav_len_);
    for (size_t i = 0; i < hist_keep; ++i) {
        win[i] = hist16k_[(hist_head_ + hist_skip + i) % hist16k_.size()];
    }
    for (size_t i = 0; i < (size_t)tail16k_; ++i) {
        win[hist_keep + i] = stage16k_[i];
    }

    StreamParams P = params_.load();

    // Silence gate on the fresh block portion.
    bool silent = false;
    if (P.silence_threshold_db > -90.0f) {
        double acc = 0.0;
        for (size_t i = 0; i < (size_t)block16k_; ++i) {
            float s = win[win.size() - need16 + i];
            acc += (double)s * s;
        }
        float rms = (float)std::sqrt(acc / std::max<size_t>(1, block16k_));
        silent = rms < db_to_amp(P.silence_threshold_db);
    }

    if (P.bypass) {
        std::fill(sola_buf_.begin(), sola_buf_.end(), 0.0f);
        std::vector<float> dry((size_t)block16k_);
        std::memcpy(dry.data(), win.data() + (win.size() - need16), dry.size() * sizeof(float));
        std::vector<float> outbuf((size_t)block_out_ + 64, 0.0f);
        size_t produced = bypass_resampler_->process(dry.data(), dry.size(),
                                                     outbuf.data(), outbuf.size());
        for (size_t i = 0; i < produced; ++i) {
            outbuf[i] = std::max(-0.999f, std::min(outbuf[i], 0.999f));
        }
        out_ring_.write(outbuf.data(), produced);
    } else if (silent) {
        // Crossfade out any lingering sola_buf_ into silence and reset phase buffer.
        std::vector<float> zeros((size_t)(block22_ + sola_overlap_ + sola_search_), 0.0f);
        std::vector<float> aligned =
            sola_crossfade(sola_buf_, zeros, (size_t)block22_, (size_t)sola_search_);
        emit_output(aligned);
    } else {
        std::shared_ptr<const SpeakerData> spk;
        {
            std::lock_guard<std::mutex> lk(speaker_mtx_);
            spk = speaker_;
        }

        // 1) content [1,149,1024] -> last stream_c_frames_ frames.
        auto content = run_session(*engine_.sess_cnt,
                                   {NamedTensor{"wav_16k", {1, (int64_t)content_wav_len_}, win}});
        const auto& cshape = content[0].shape;  // [1, 149, 1024]
        int total_c = (int)cshape[1];
        int feat    = (int)cshape[2];
        NamedTensor cnt_win;
        cnt_win.name = "content_feat";
        cnt_win.shape = {1, stream_c_frames_, feat};
        const std::vector<float>& cdata = content[0].data;
        cnt_win.data.assign(cdata.begin() + (size_t)(total_c - stream_c_frames_) * feat,
                            cdata.end());

        // 2) regulator -> cond [1, 70, 384]; cat prompt_cond -> [1, 242, 384].
        auto cond = run_session(*engine_.sess_reg, {cnt_win});
        const int cond_frames = (int)cond[0].shape[1];
        const int cond_dim    = (int)cond[0].shape[2];
        const int cat_frames  = prompt_frames_ + cond_frames;  // 242
        std::vector<float> cat((size_t)cat_frames * cond_dim);
        std::memcpy(cat.data(), spk->prompt_cond.data(),
                    (size_t)prompt_frames_ * cond_dim * sizeof(float));
        std::memcpy(cat.data() + (size_t)prompt_frames_ * cond_dim, cond[0].data.data(),
                    (size_t)cond_frames * cond_dim * sizeof(float));

        // 3) CFG batch 2: [real; zeros] for cond/style/prompt_x; x duplicated.
        std::vector<float> cond2((size_t)2 * cat_frames * cond_dim, 0.0f);
        std::memcpy(cond2.data(), cat.data(), cat.size() * sizeof(float));
        std::vector<float> style2(2 * spk->style_emb.size(), 0.0f);
        std::memcpy(style2.data(), spk->style_emb.data(),
                    spk->style_emb.size() * sizeof(float));
        std::vector<float> prompt_x2((size_t)2 * n_mels_ * total_dit_frames_, 0.0f);
        std::memcpy(prompt_x2.data(), spk->prompt_x.data(),
                    spk->prompt_x.size() * sizeof(float));
        std::vector<float> mask2((size_t)2 * 1 * total_dit_frames_, 1.0f);

        std::vector<float> x((size_t)n_mels_ * total_dit_frames_, 0.0f);
        {
            // Draw the full frame like numpy rng.standard_normal((1, 80, 242))
            // (same draw count per block), then pin the prompt region to zero.
            std::normal_distribution<float> dist(0.0f, 1.0f);
            for (auto& v : x) v = dist(rng_);
            for (int m = 0; m < n_mels_; ++m) {
                std::fill(x.begin() + (size_t)m * total_dit_frames_,
                          x.begin() + (size_t)m * total_dit_frames_ + prompt_frames_, 0.0f);
            }
        }

        // 4) Euler CFM with CFG (t_span float32 like numpy linspace).
        const int steps = P.diffusion_steps;
        std::vector<float> t_span((size_t)steps + 1);
        for (int i = 0; i <= steps; ++i) {
            t_span[i] = (float)((double)i / (double)steps);
        }
        for (int s = 1; s <= steps; ++s) {
            float t_cur[2] = {t_span[s - 1], t_span[s - 1]};
            float dt       = t_span[s] - t_span[s - 1];

            std::vector<float> x2(2 * x.size());
            std::memcpy(x2.data(), x.data(), x.size() * sizeof(float));
            std::memcpy(x2.data() + x.size(), x.data(), x.size() * sizeof(float));

            auto v = run_session(*engine_.sess_dit,
                                 {NamedTensor{"x", {2, n_mels_, total_dit_frames_}, x2},
                                  NamedTensor{"prompt_x", {2, n_mels_, total_dit_frames_}, prompt_x2},
                                  NamedTensor{"t", {2}, std::vector<float>(t_cur, t_cur + 2)},
                                  NamedTensor{"cond", {2, cat_frames, cond_dim}, cond2},
                                  NamedTensor{"style", {2, (int64_t)spk->style_emb.size()}, style2},
                                  NamedTensor{"mask", {2, 1, total_dit_frames_}, mask2}});
            const std::vector<float>& vd = v[0].data;  // [2, 80, 242]
            const float* v_cond   = vd.data();
            const float* v_uncond = vd.data() + x.size();
            for (size_t i = 0; i < x.size(); ++i) {
                float vv = (1.0f + P.cfg_rate) * v_cond[i] - P.cfg_rate * v_uncond[i];
                x[i] += dt * vv;
            }
            // Prompt region is conditioning, not state: re-zero after every
            // step (the reference does x[:, :, :prompt] = 0 inside the loop).
            for (int m = 0; m < n_mels_; ++m) {
                std::fill(x.begin() + (size_t)m * total_dit_frames_,
                          x.begin() + (size_t)m * total_dit_frames_ + prompt_frames_, 0.0f);
            }
        }

        // 5) Vocoder on x[:, :, prompt_frames:] -> (mag, phase) -> hift_istft.
        const int mel_frames = total_dit_frames_ - prompt_frames_;  // 70
        std::vector<float> mel((size_t)n_mels_ * mel_frames);
        for (int m = 0; m < n_mels_; ++m) {
            std::memcpy(mel.data() + (size_t)m * mel_frames,
                        x.data() + (size_t)m * total_dit_frames_ + prompt_frames_,
                        (size_t)mel_frames * sizeof(float));
        }
        if (dump_prefix) {
            static std::atomic<int> blk{0};
            int b = blk.fetch_add(1);
            auto dump = [&](const char* tag, const float* d, size_t n) {
                char path[512];
                std::snprintf(path, sizeof(path), "%s_blk%02d_%s.f32", dump_prefix, b, tag);
                FILE* f = std::fopen(path, "wb");
                if (f) { std::fwrite(d, sizeof(float), n, f); std::fclose(f); }
            };
            dump("win", win.data(), win.size());
            dump("cond", cat.data(), cat.size());
            dump("mel", mel.data(), mel.size());
        }
        auto voc = run_session(*engine_.sess_voc,
                               {NamedTensor{"mel", {1, n_mels_, mel_frames}, mel}});
        // voc: [mag, phase], each [1, n_fft/2+1, n_frames].
        size_t n_frames = (size_t)voc[0].shape[2];
        int istft_n_fft = 16, istft_hop = 4;
        auto it_n = engine_.manifest.models.find("vocoder");
        if (it_n != engine_.manifest.models.end()) {
            istft_n_fft = it_n->second.istft_n_fft > 0 ? it_n->second.istft_n_fft : 16;
            istft_hop   = it_n->second.istft_hop_len > 0 ? it_n->second.istft_hop_len : 4;
        }
        std::vector<float> wav22 = hift_istft(voc[0].data.data(), voc[1].data.data(),
                                              n_frames, istft_n_fft, istft_hop);

        // 6) Slice [block + sola_overlap + sola_search] right before the
        //    right-lookahead tail, then SOLA-align with the previous block.
        const int take   = block22_ + sola_overlap_ + sola_search_;
        size_t L         = wav22.size();
        size_t slice_end = L > (size_t)tail22_ ? L - (size_t)tail22_ : L;
        size_t slice_beg = slice_end > (size_t)take ? slice_end - (size_t)take : 0;
        std::vector<float> slice(wav22.begin() + slice_beg, wav22.begin() + slice_end);
        std::vector<float> aligned =
            sola_crossfade(sola_buf_, slice, (size_t)block22_, (size_t)sola_search_);
        emit_output(aligned);
    }

    auto t1 = std::chrono::steady_clock::now();
    double infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double block_ms = (double)block22_ * 1000.0 / sr_;
    std::lock_guard<std::mutex> lk(metrics_mtx_);
    metrics_.last_infer_ms = (float)infer_ms;
    double rtf = infer_ms / block_ms;
    metrics_.avg_rtf = metrics_.avg_rtf == 0.0f ? (float)rtf
                                                : (float)(0.9 * metrics_.avg_rtf + 0.1 * rtf);
    metrics_.processed_blocks++;
}

}  // namespace svz
