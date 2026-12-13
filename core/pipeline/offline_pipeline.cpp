#include "offline_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "dsp/audio_fx.hpp"
#include "dsp/audio_io.hpp"
#include "dsp/resampler.hpp"
#include "utils/logger.hpp"

namespace svz {

namespace {
float rms_db(const std::vector<float>& v) {
    if (v.empty()) return -120.0f;
    double acc = 0.0;
    for (float s : v) acc += (double)s * s;
    double rms = std::sqrt(acc / (double)v.size());
    return (float)(20.0 * std::log10(rms + 1e-12));
}
}  // namespace

svz_status_t offline_convert_file(
    SvzEngine&   engine,
    SpeakerData& speaker,
    const std::string& input_path,
    const std::string& output_path,
    const svz_vc_params_t& params,
    svz_progress_callback_t progress_cb,
    void* user_data,
    CancelToken* cancel) {
    const Manifest& mf = engine.manifest;
    const int sr   = mf.sample_rate;
    const int sr_c = mf.content_sample_rate;
    const int hop  = mf.hop_size;
    const int prompt_frames = mf.prompt_frames;
    const int chunk_frames  = mf.chunk_frames;
    const int total_dit     = mf.total_dit_frames;
    const int content_wav_len = mf.content_wav_len;
    const int cond_dim      = speaker.cond_dim;
    const int n_mels        = mf.n_mels;

    if (chunk_frames <= 0 || total_dit <= 0 || content_wav_len <= 0) {
        svz::set_last_error("offline pipeline: manifest static_shapes incomplete");
        return SVZ_ERR_MODEL_LOAD;
    }

    auto report = [&](float p, const char* stage) {
        if (progress_cb) progress_cb(p, stage, user_data);
    };
    auto is_cancelled = [&]() { return cancel && cancel->cancelled.load(); };

    // ---- Load & resample source -------------------------------------------
    report(0.0f, "loading");
    WavData src = load_wav_mono(input_path);
    std::vector<float> src22 = resample(src.samples.data(), src.samples.size(),
                                        src.sample_rate, sr);
    std::vector<float> src16 = resample(src22.data(), src22.size(), sr, sr_c);

    if (params.bypass) {
        save_wav_pcm16(output_path, src22.data(), src22.size(), sr);
        report(1.0f, "done");
        return SVZ_OK;
    }

    // ---- Precompute CFG-prompt tensors ------------------------------------
    const int64_t T = total_dit;
    const int64_t P = prompt_frames;
    std::vector<float> prompt_x_cfg = speaker.prompt_x;             // [M, T]
    prompt_x_cfg.insert(prompt_x_cfg.end(), speaker.prompt_x.size(), 0.0f);
    // -> [2, M, T]
    std::vector<float> style_cfg = speaker.style_emb;
    style_cfg.insert(style_cfg.end(), speaker.style_emb.size(), 0.0f);
    // -> [2, style_dim]

    const int overlap_frames = 43;  // ~0.5 s, matching the reference
    const int overlap_samples_22k = overlap_frames * hop;
    const int stride_frames = chunk_frames - overlap_frames;
    const int stride_samples_16k = (int)((int64_t)stride_frames * hop * sr_c / sr);
    const int chunk_samples_22k = chunk_frames * hop;

    CfmParams cfm{std::max(1, params.diffusion_steps), params.cfg_rate, 42};
    CfmSolver solver(engine, cfm);
    std::mt19937_64 rng(42);

    std::vector<float> output;
    size_t pos16 = 0;
    const size_t total16 = src16.size();
    int chunk_idx = 0;

    std::vector<float> prev_tail;
    int64_t total_chunks = (int64_t)((total16 + stride_samples_16k - 1) / stride_samples_16k);

    auto reg_inputs = input_names(*engine.sess_reg);
    std::string reg_in = reg_inputs.empty() ? "indices_wide" : reg_inputs[0];

    while (pos16 < total16) {
        if (is_cancelled()) {
            svz::set_last_error("cancelled");
            return SVZ_ERR_CANCELLED;
        }
        size_t seg_len = std::min((size_t)content_wav_len, total16 - pos16);
        std::vector<float> seg((size_t)content_wav_len, 0.0f);
        std::copy_n(src16.data() + pos16, seg_len, seg.begin());

        int valid_frames = std::min(chunk_frames,
            std::max(1, (int)std::ceil((double)seg_len / sr_c * sr / hop)));
        int valid_samples_22k = std::min(chunk_samples_22k,
            (int)((int64_t)seg_len * sr / sr_c));

        // silence gate: skip diffusion entirely for near-silent buckets
        float chunk_rms_db = rms_db(seg);
        std::vector<float> wav_chunk;
        if (params.silence_threshold_db > -90.0f && chunk_rms_db < params.silence_threshold_db) {
            wav_chunk.assign((size_t)valid_samples_22k, 0.0f);
        } else {
            auto cnt = run_session(*engine.sess_cnt, {{"wav_16k", {1, content_wav_len}, seg}});
            NamedTensor fwd;
            fwd.name     = reg_in;
            fwd.shape    = cnt[0].shape;
            fwd.is_int64 = cnt[0].is_int64;
            if (fwd.is_int64) fwd.data_i64 = cnt[0].data_i64;
            else              fwd.data     = cnt[0].data;
            auto cond = run_session(*engine.sess_reg, {fwd});
            if ((int64_t)cond[0].shape[1] != chunk_frames) {
                svz::set_last_error("regulator output frames mismatch");
                return SVZ_ERR_RUNTIME;
            }

            // cat_cond [1, T, C]; cfg batch
            std::vector<float> cat_cond((size_t)T * cond_dim);
            std::copy(speaker.prompt_cond.begin(), speaker.prompt_cond.end(), cat_cond.begin());
            const size_t cond_chunk_off = (size_t)speaker.prompt_cond.size();  // P * C
            const size_t cond_chunk_len = (size_t)chunk_frames * cond_dim;
            std::copy_n(cond[0].data.begin(), std::min(cond_chunk_len, cond[0].data.size()),
                        cat_cond.begin() + cond_chunk_off);

            std::vector<float> cond_cfg = cat_cond;
            cond_cfg.insert(cond_cfg.end(), cat_cond.size(), 0.0f);

            std::vector<float> mask_cfg((size_t)2 * T, 0.0f);
            const int64_t on = std::min<int64_t>(T, P + valid_frames);
            std::fill_n(mask_cfg.begin(), on, 1.0f);
            std::fill_n(mask_cfg.begin() + T, on, 1.0f);

            std::vector<float> x = solver.solve(prompt_x_cfg, style_cfg, cond_cfg, mask_cfg, rng);
            // vc_mel = x[:, :, P:]
            std::vector<float> vc_mel((size_t)n_mels * chunk_frames);
            for (int m = 0; m < n_mels; ++m) {
                std::copy_n(&x[(size_t)m * T + P], chunk_frames,
                            &vc_mel[(size_t)m * chunk_frames]);
            }

            auto wav_out = run_session(*engine.sess_voc, {{"mel", {1, n_mels, chunk_frames}, vc_mel}});
            wav_chunk = wav_out[0].data;
            wav_chunk.resize(std::min(wav_chunk.size(), (size_t)valid_samples_22k));
        }

        // dry/wet mix against the (aligned) source chunk
        if (params.dry_wet_mix < 1.0f) {
            size_t src_off = (size_t)((int64_t)pos16 * sr / sr_c);
            for (size_t i = 0; i < wav_chunk.size() && src_off + i < src22.size(); ++i) {
                wav_chunk[i] = params.dry_wet_mix * wav_chunk[i] +
                               (1.0f - params.dry_wet_mix) * src22[src_off + i];
            }
        }

        if (output.empty()) {
            output.insert(output.end(), wav_chunk.begin(), wav_chunk.end());
        } else {
            size_t ov = std::min((size_t)overlap_samples_22k,
                                 std::min(prev_tail.size(), wav_chunk.size()));
            if (ov > 0) {
                output.resize(output.size() - ov);  // drop prev tail, replaced by crossfade
                std::vector<float> faded = crossfade_chunks(prev_tail, wav_chunk, ov);
                output.insert(output.end(), faded.begin(), faded.end());
            } else {
                output.insert(output.end(), wav_chunk.begin(), wav_chunk.end());
            }
        }
        prev_tail = wav_chunk;

        ++chunk_idx;
        report(0.05f + 0.9f * (float)chunk_idx / (float)std::max<int64_t>(total_chunks, 1),
               "converting");

        if (pos16 + content_wav_len >= total16) break;
        pos16 += stride_samples_16k;
    }

    output.resize(std::min(output.size(), src22.size()));
    report(0.97f, "saving");
    save_wav_pcm16(output_path, output.data(), output.size(), sr);
    report(1.0f, "done");
    return SVZ_OK;
}

}  // namespace svz
