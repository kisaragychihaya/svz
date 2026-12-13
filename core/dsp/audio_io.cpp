#include "audio_io.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"

namespace svz {

WavData load_wav_mono(const std::string& path) {
    drwav wav;
    if (!drwav_init_file(&wav, path.c_str(), nullptr)) {
        throw std::runtime_error("failed to open WAV: " + path);
    }
    const int sample_rate = (int)wav.sampleRate;
    std::vector<float> interleaved((size_t)wav.totalPCMFrameCount * wav.channels);
    drwav_read_pcm_frames_f32(&wav, (drwav_uint64)wav.totalPCMFrameCount, interleaved.data());
    const size_t frames = (size_t)wav.totalPCMFrameCount;
    const unsigned ch = wav.channels;
    std::vector<float> mono(frames);
    for (size_t i = 0; i < frames; ++i) {
        float acc = 0.0f;
        for (unsigned c = 0; c < ch; ++c) acc += interleaved[i * ch + c];
        mono[i] = acc / (float)ch;
    }
    drwav_uninit(&wav);
    float peak = 0.0f;
    for (float v : mono) peak = std::max(peak, std::fabs(v));
    if (peak > 1.0f) {
        for (float& v : mono) v /= peak;
    }
    WavData out;
    out.samples = std::move(mono);
    out.sample_rate = sample_rate;
    return out;
}

void save_wav_pcm16(const std::string& path, const float* samples, size_t num_samples,
                    int sample_rate) {
    drwav_data_format fmt;
    fmt.container     = drwav_container_riff;
    fmt.format        = DR_WAVE_FORMAT_PCM;
    fmt.channels      = 1;
    fmt.sampleRate    = (drwav_uint32)sample_rate;
    fmt.bitsPerSample = 16;
    drwav wav;
    if (!drwav_init_file_write(&wav, path.c_str(), &fmt, nullptr)) {
        throw std::runtime_error("failed to create WAV: " + path);
    }
    std::vector<drwav_int16> pcm(num_samples);
    for (size_t i = 0; i < num_samples; ++i) {
        float v = std::clamp(samples[i], -0.999f, 0.999f);
        pcm[i]  = (drwav_int16)std::lround(v * 32767.0f);
    }
    drwav_write_pcm_frames(&wav, (drwav_uint64)num_samples, pcm.data());
    drwav_uninit(&wav);
}

}  // namespace svz
