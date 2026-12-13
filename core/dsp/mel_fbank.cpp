#include "mel_fbank.hpp"
#include "dsp_common.hpp"
#include "fft.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace svz {

std::vector<float> kaldi_fbank(const float* wav_16k, size_t num_samples,
                               int num_mel_bins, int sr) {
    const int win_len = 400, hop_len = 160, n_fft = 512;
    std::vector<double> wav(wav_16k, wav_16k + num_samples);
    if (wav.size() < (size_t)win_len) {
        wav.resize(win_len, 0.0);
    }
    const size_t n_frames = 1 + (wav.size() - win_len) / hop_len;

    // HTK-style mel scale used by Kaldi (1127*log(1+hz/700))
    auto hz_to_mel = [](double hz) { return 1127.0 * std::log(1.0 + hz / 700.0); };

    const double m_low  = hz_to_mel(20.0);
    const double m_high = hz_to_mel(sr / 2.0);
    std::vector<double> m_pts(num_mel_bins + 2);
    for (size_t i = 0; i < m_pts.size(); ++i) {
        m_pts[i] = m_low + (m_high - m_low) * (double)i / (double)(m_pts.size() - 1);
    }
    const int n_freqs = n_fft / 2 + 1;
    std::vector<double> fft_mels(n_freqs);
    for (int k = 0; k < n_freqs; ++k) {
        fft_mels[k] = hz_to_mel((sr / 2.0) * (double)k / (double)(n_freqs - 1));
    }
    std::vector<double> bins((size_t)num_mel_bins * n_freqs, 0.0);
    for (int m = 0; m < num_mel_bins; ++m) {
        for (int k = 0; k < n_freqs; ++k) {
            double up   = (fft_mels[k] - m_pts[m]) / (m_pts[m + 1] - m_pts[m]);
            double down = (m_pts[m + 2] - fft_mels[k]) / (m_pts[m + 2] - m_pts[m + 1]);
            bins[(size_t)m * n_freqs + k] = std::max(0.0, std::min(up, down));
        }
    }

    // Povey window: hann^0.85
    std::vector<double> povey(win_len);
    for (int i = 0; i < win_len; ++i) {
        povey[i] = std::pow(0.5 - 0.5 * std::cos(2.0 * svz::kPi * (double)i / (win_len - 1)), 0.85);
    }

    const double eps32 = (double)std::numeric_limits<float>::epsilon();
    std::vector<float> fbank(n_frames * num_mel_bins);

    std::vector<double> frame(win_len), windowed(n_fft, 0.0);
    std::vector<std::complex<double>> spec(n_freqs);
    std::vector<double> power(n_freqs);

    for (size_t t = 0; t < n_frames; ++t) {
        const double* base = wav.data() + t * hop_len;
        double mean = 0.0;
        for (int i = 0; i < win_len; ++i) mean += base[i];
        mean /= win_len;
        for (int i = 0; i < win_len; ++i) frame[i] = base[i] - mean;
        // pre-emphasis (y[0] = x[0]*(1-0.97)); zero-pad 400 -> 512 like np.fft.rfft(n=512)
        windowed[0] = frame[0] * 0.03 * povey[0];
        for (int i = 1; i < win_len; ++i) {
            windowed[i] = (frame[i] - 0.97 * frame[i - 1]) * povey[i];
        }
        std::fill(windowed.begin() + win_len, windowed.end(), 0.0);
        rfft_f64(windowed.data(), (size_t)n_fft, reinterpret_cast<double*>(spec.data()));
        for (int k = 0; k < n_freqs; ++k) {
            double re = spec[k].real(), im = spec[k].imag();
            power[k] = re * re + im * im;
        }
        for (int m = 0; m < num_mel_bins; ++m) {
            double e = 0.0;
            const double* brow = &bins[(size_t)m * n_freqs];
            for (int k = 0; k < n_freqs; ++k) e += power[k] * brow[k];
            fbank[t * num_mel_bins + m] = (float)std::log(std::max(e, eps32));
        }
    }

    // utterance CMN: subtract per-bin mean over frames
    for (int m = 0; m < num_mel_bins; ++m) {
        double mean = 0.0;
        for (size_t t = 0; t < n_frames; ++t) mean += fbank[t * num_mel_bins + m];
        mean /= (double)n_frames;
        for (size_t t = 0; t < n_frames; ++t) fbank[t * num_mel_bins + m] -= (float)mean;
    }
    return fbank;
}

}  // namespace svz
