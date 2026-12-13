#include "stft.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

#include "dsp_common.hpp"
#include "fft.hpp"

namespace svz {

namespace {
using cfloat = std::complex<float>;

// Slaney mel scale (librosa hz_to_mel / mel_to_hz with htk=False)
double hz_to_mel_slaney(double hz) {
    const double f_sp = 200.0 / 3.0;
    double mel = hz / f_sp;
    if (hz >= 1000.0) {
        const double min_log_mel = 1000.0 / f_sp;  // 15.0
        const double logstep   = std::log(6.4) / 27.0;
        mel = min_log_mel + std::log(hz / 1000.0) / logstep;
    }
    return mel;
}

double mel_to_hz_slaney(double mel) {
    const double f_sp = 200.0 / 3.0;
    double hz = mel * f_sp;
    const double min_log_mel = 15.0;
    if (mel >= min_log_mel) {
        const double logstep = std::log(6.4) / 27.0;
        hz = 1000.0 * std::exp(logstep * (mel - min_log_mel));
    }
    return hz;
}
}  // namespace

MelBasis::MelBasis(const MelConfig& cfg) : cfg_(cfg) {
    if (cfg_.fmax <= 0.0f) cfg_.fmax = (float)cfg_.sr / 2.0f;
    n_freqs_ = cfg_.n_fft / 2 + 1;

    std::vector<double> mel_points(cfg_.n_mels + 2);
    const double m_lo = hz_to_mel_slaney(cfg_.fmin);
    const double m_hi = hz_to_mel_slaney(cfg_.fmax);
    for (size_t i = 0; i < mel_points.size(); ++i) {
        double m = m_lo + (m_hi - m_lo) * (double)i / (double)(mel_points.size() - 1);
        mel_points[i] = mel_to_hz_slaney(m);
    }

    basis_.assign((size_t)cfg_.n_mels * n_freqs_, 0.0f);
    // librosa Slaney triangles are piecewise-linear in HZ domain between
    // mel-spaced anchor frequencies (not linear in the mel domain).
    std::vector<double> fft_hz(n_freqs_);
    for (int k = 0; k < n_freqs_; ++k) {
        fft_hz[k] = (double)cfg_.sr / 2.0 * (double)k / (double)(n_freqs_ - 1);
    }

    for (int m = 0; m < cfg_.n_mels; ++m) {
        double f_lo = mel_points[m], f_c = mel_points[m + 1], f_hi = mel_points[m + 2];
        for (int k = 0; k < n_freqs_; ++k) {
            double lower = (fft_hz[k] - f_lo) / (f_c - f_lo);
            double upper = (f_hi - fft_hz[k]) / (f_hi - f_c);
            double v = std::max(0.0, std::min(lower, upper));
            // Slaney-style area normalization: enorm = 2/(mel_f[m+2]-mel_f[m])
            v *= 2.0 / (f_hi - f_lo);
            basis_[(size_t)m * n_freqs_ + k] = (float)v;
        }
    }
}

std::vector<float> mel_spectrogram(const float* wav, size_t num_samples,
                                   const MelBasis& basis, size_t* out_frames) {
    const MelConfig& cfg = basis.config();
    const int pad = (cfg.n_fft - cfg.hop_size) / 2;
    const size_t n_padded = num_samples + 2 * (size_t)pad;
    std::vector<float> y_padded(n_padded);
    // np.pad(mode="reflect"): left edge out[i] = in[pad-i], right edge out[n+i] = in[n-2-i]
    auto reflect_idx = [](int64_t idx, int64_t n) {
        while (idx < 0 || idx >= n) {
            if (idx < 0) idx = -idx;
            if (idx >= n) idx = 2 * (n - 1) - idx;
        }
        return idx;
    };
    for (int i = 0; i < pad; ++i) {
        y_padded[i] = wav[reflect_idx((int64_t)pad - i, (int64_t)num_samples)];
    }
    std::copy(wav, wav + num_samples, y_padded.begin() + pad);
    for (int i = 0; i < pad; ++i) {
        y_padded[pad + num_samples + i] =
            wav[reflect_idx((int64_t)num_samples - 2 - i, (int64_t)num_samples)];
    }

    const int n_frames = 1 + (int)((n_padded - cfg.win_size) / cfg.hop_size);
    if (n_frames <= 0) {
        throw std::runtime_error("mel_spectrogram: audio too short");
    }

    std::vector<float> hann(cfg.win_size);
    for (int i = 0; i < cfg.win_size; ++i) {
        hann[i] = 0.5f - 0.5f * std::cos(2.0f * (float)svz::kPi * (float)i / (float)cfg.win_size);
    }

    const int n_freqs = cfg.n_fft / 2 + 1;
    std::vector<float> mag_all((size_t)n_frames * n_freqs);

    for (int t = 0; t < n_frames; ++t) {
        std::vector<float> frame(cfg.n_fft, 0.0f);
        const float* base = y_padded.data() + (size_t)t * cfg.hop_size;
        for (int i = 0; i < cfg.win_size; ++i) frame[i] = base[i] * hann[i];
        std::vector<cfloat> spec(n_freqs);
        rfft_f32(frame.data(), (size_t)cfg.n_fft, reinterpret_cast<float*>(spec.data()));
        for (int k = 0; k < n_freqs; ++k) {
            float re = spec[k].real(), im = spec[k].imag();
            mag_all[(size_t)t * n_freqs + k] = std::sqrt(re * re + im * im + 1e-9f);
        }
    }

    // mel = basis @ mag.T -> [n_mels, n_frames]; log(clamp(x, 1e-5))
    const int n_mels = basis.nMels();
    std::vector<float> out((size_t)n_mels * n_frames);
    const std::vector<float>& B = basis.data();
    for (int m = 0; m < n_mels; ++m) {
        for (int t = 0; t < n_frames; ++t) {
            double acc = 0.0;
            const float* brow = &B[(size_t)m * n_freqs];
            const float* mcol = &mag_all[(size_t)t * n_freqs];
            for (int k = 0; k < n_freqs; ++k) acc += (double)brow[k] * (double)mcol[k];
            acc = std::max(acc, 1e-5);
            out[(size_t)m * n_frames + t] = (float)std::log(acc);
        }
    }
    if (out_frames) *out_frames = (size_t)n_frames;
    return out;
}

std::vector<float> hift_istft(const float* mag, const float* phase,
                              size_t n_frames, int n_fft, int hop_len) {
    const int n_freqs = n_fft / 2 + 1;
    std::vector<float> win(n_fft);
    for (int i = 0; i < n_fft; ++i) {
        win[i] = 0.5f - 0.5f * std::cos(2.0f * (float)svz::kPi * (float)i / (n_fft - 1));
    }

    const size_t out_len = (size_t)(n_frames - 1) * hop_len + n_fft;
    std::vector<double> y(out_len, 0.0), w_sum(out_len, 0.0);

    std::vector<cfloat> spec(n_freqs);
    std::vector<float> frame_time(n_fft);
    std::vector<double> w2(n_fft);
    for (int i = 0; i < n_fft; ++i) w2[i] = (double)win[i] * win[i];

    for (size_t t = 0; t < n_frames; ++t) {
        for (int k = 0; k < n_freqs; ++k) {
            float m = mag[(size_t)k * n_frames + t];
            float p = phase[(size_t)k * n_frames + t];
            spec[k] = cfloat(m * std::cos(p), m * std::sin(p));
        }
        irfft_f32(reinterpret_cast<const float*>(spec.data()), (size_t)n_fft,
                  frame_time.data());
        size_t s = t * (size_t)hop_len;
        for (int i = 0; i < n_fft; ++i) {
            y[s + i] += (double)frame_time[i] * win[i];
            w_sum[s + i] += w2[i];
        }
    }

    const int pad = n_fft / 2;
    std::vector<float> out(out_len - 2 * (size_t)pad);
    for (size_t i = 0; i < out.size(); ++i) {
        double w = std::max(w_sum[i + pad], 1e-8);
        double v = y[i + pad] / w;
        out[i] = (float)std::clamp(v, -0.99, 0.99);
    }
    return out;
}

}  // namespace svz
