#pragma once

#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "pipeline/engine_internal.hpp"
#include "pipeline/speaker_cache.hpp"
#include "svz_api.h"
#include "utils/ring_buffer.hpp"

namespace svz {

// Hot-updatable conversion parameters (atomic-swapped by the ABI layer).
struct StreamParams {
    int   diffusion_steps      = 8;
    float cfg_rate             = 0.7f;
    float silence_threshold_db = -55.0f;  // <= -90 disables the gate
    int   bypass               = 0;
};

struct StreamMetrics {
    float    last_infer_ms    = 0.0f;
    float    avg_rtf          = 0.0f;
    float    algo_latency_ms  = 0.0f;
    uint64_t processed_blocks = 0;
    uint64_t underrun_count   = 0;
};

// Realtime Profile-A streaming pipeline (plan §4.4/§5.3, ported from
// infer_realtime_v1_ort.py). Threading: push()/pop() only touch SPSC rings and
// may be called from audio-callback threads; all inference runs on an internal
// worker thread; set_speaker()/update_params() are safe from any thread.
//
// Sizes governed by the model's static shapes (manifest static_shapes), not by
// svz_stream_config_t block_ms/lookahead_ms — those are display hints (they
// feed algo_latency_ms) plus sola_search_ms for the SOLA search window.
class RealtimePipeline {
public:
    RealtimePipeline(SvzEngine& engine, std::shared_ptr<const SpeakerData> speaker,
                     const svz_stream_config_t& cfg, const StreamParams& params);
    ~RealtimePipeline();

    RealtimePipeline(const RealtimePipeline&)            = delete;
    RealtimePipeline& operator=(const RealtimePipeline&) = delete;

    // Producer side (capture thread): mono f32 at cfg.input_sample_rate.
    svz_status_t push(const float* pcm, size_t num_samples);
    // Consumer side (playback thread): mono f32 at cfg.output_sample_rate.
    size_t       available() const;
    svz_status_t pop(float* out_pcm, size_t max_samples, size_t* out_read);

    void set_speaker(std::shared_ptr<const SpeakerData> speaker);
    void update_params(const StreamParams& params);
    void reset();
    StreamMetrics metrics() const;
    int  output_sample_rate() const { return out_sr_; }
    int  input_sample_rate() const { return in_sr_; }

private:
    void worker_loop();
    void process_block();  // one inference step
    void emit_output(const std::vector<float>& wav22);
    void validate_speaker(const SpeakerData& spk);

    SvzEngine& engine_;

    // Speaker/parameters are swapped atomically under a short mutex.
    std::mutex                            speaker_mtx_;
    std::shared_ptr<const SpeakerData>    speaker_;
    std::atomic<StreamParams>             params_;

    SpscRingBuffer in_ring_;    // input-rate samples (producer: push)
    SpscRingBuffer out_ring_;   // output-rate samples (consumer: pop)

    std::thread       worker_;
    std::atomic<bool> stop_{false};

    // Streaming state (worker only except reset()).
    std::unique_ptr<struct SoxrStream> in_resampler_;    // in_sr -> 16k
    std::unique_ptr<struct SoxrStream> out_resampler_;   // 22.05k -> out_sr
    std::unique_ptr<struct SoxrStream> bypass_resampler_;  // 16k -> out_sr
    std::deque<float> stage16k_;      // resampled input awaiting consumption
    std::vector<float> hist16k_;      // content model window ring (zeros = left pad)
    size_t             hist_head_ = 0;
    std::vector<float> sola_buf_;
    std::mt19937       rng_;
    bool               warned_drywet_ = false;

    // Metrics.
    mutable std::mutex metrics_mtx_;
    StreamMetrics      metrics_;

    // Manifest-derived constants.
    int sr_ = 22050, sr_c_ = 16000, n_mels_ = 80;
    int prompt_frames_ = 172, chunk_frames_ = 26, context_frames_ = 44;
    int total_dit_frames_ = 242, content_wav_len_ = 48000, stream_c_frames_ = 41;
    int lookahead_frames_ = 8, dit_cfg_batch_ = 2;
    int block22_ = 6656, tail22_ = 2048, block16k_ = 4829, tail16k_ = 1486;
    int sola_overlap_ = 1764, sola_search_ = 441;
    int in_sr_ = 48000, out_sr_ = 22050;
    int in_chunk_ = 0;          // input-rate samples consumed per block
    int block_out_ = 0;         // output-rate samples produced per block
};

}  // namespace svz
