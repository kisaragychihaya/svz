#pragma once

#include <cstddef>
#include <vector>

namespace svz {

struct MelConfig {
    int   n_fft    = 1024;
    int   hop_size = 256;
    int   win_size = 1024;
    int   n_mels   = 80;
    int   sr       = 22050;
    float fmin     = 0.0f;
    float fmax     = -1.0f;  // <= 0 -> sr/2
};

// Slaney mel filterbank matrix [n_mels x (n_fft/2+1)], row-major.
// Matches librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax) with htk=False.
class MelBasis {
public:
    explicit MelBasis(const MelConfig& cfg);
    const MelConfig& config() const { return cfg_; }
    const std::vector<float>& data() const { return basis_; }
    int nMels() const { return cfg_.n_mels; }
    int nFreqs() const { return n_freqs_; }

private:
    MelConfig cfg_;
    int       n_freqs_;
    std::vector<float> basis_;
};

// Log-mel spectrogram matching Seed-VC modules/audio.py (periodic Hann window,
// reflect padding, mag = sqrt(re^2+im^2+1e-9), log(clamp(x,1e-5))).
// Input: mono waveform at cfg.sr. Output: [n_mels x n_frames] row-major.
std::vector<float> mel_spectrogram(const float* wav, size_t num_samples,
                                   const MelBasis& basis, size_t* out_frames);

// Reconstruct waveform from HiFT (mag, phase) output matching torch.istft
// with hann(n_fft, fftbins=True) window and win^2 overlap normalization.
// mag/phase: [n_freqs x n_frames] row-major (n_freqs = n_fft/2+1).
// Returns clipped [-0.99, 0.99] waveform of (n_frames-1)*hop + n_fft - n_fft samples.
std::vector<float> hift_istft(const float* mag, const float* phase,
                              size_t n_frames, int n_fft, int hop_len);

}  // namespace svz
