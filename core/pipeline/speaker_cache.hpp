#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "pipeline/engine_internal.hpp"

namespace svz {

// Precomputed speaker feature package (§4.3):
//   style_emb  [1, 192]
//   prompt_cond[1, prompt_frames, cond_dim]
//   prompt_x   [1, n_mels, total_dit_frames]
struct SpeakerData {
    std::string profile;
    int    n_mels          = 80;
    int    prompt_frames   = 172;
    int    total_dit_frames= 0;
    int    cond_dim        = 0;
    std::vector<float> style_emb;    // 192
    std::vector<float> prompt_cond;  // prompt_frames * cond_dim
    std::vector<float> prompt_x;     // n_mels * total_dit_frames
};

// Extract speaker features from mono PCM at any sample rate (resampled
// internally to the model's content/sample rates).
SpeakerData build_speaker(SvzEngine& engine, const float* pcm, size_t num_samples, int sample_rate);

// .svzspk serialization (magic SVZSPK01 + version + profile + dims + arrays).
void   speaker_save(const SpeakerData& spk, const std::string& path);
SpeakerData speaker_load(const std::string& path, const std::string& expected_profile);

}  // namespace svz
