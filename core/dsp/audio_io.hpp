#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace svz {

struct WavData {
    std::vector<float> samples;  // mono, float32 [-1, 1]
    int                sample_rate = 0;
};

// Load a WAV file as mono float32 (peak-normalized to <= 1.0, matching the
// reference load_audio_mono). Multi-channel inputs are averaged down.
WavData load_wav_mono(const std::string& path);

// Save mono float32 as 16-bit PCM WAV, clipping to [-0.999, 0.999] like the
// reference save_audio (soundfile PCM_16 default).
void save_wav_pcm16(const std::string& path, const float* samples, size_t num_samples,
                    int sample_rate);

}  // namespace svz
