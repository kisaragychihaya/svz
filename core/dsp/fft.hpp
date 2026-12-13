// Self-contained iterative radix-2 Cooley-Tukey FFT (double-precision core).
//
// Replaces pocketfft after a deterministic miscompilation was observed with
// MSVC 14.44 (correct for constant inputs, silent zeros/garbage for real audio;
// reproduced in tests/test_fft_repro.cpp against both the official and fork
// headers, optimization on and off).
//
// Numerical path matches numpy.fft: float32 inputs are computed in double and
// rounded back to float32.
#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

#include "dsp_common.hpp"

namespace svz {
namespace fft_detail {

template <typename T>
inline void fft_core(std::complex<T>* a, size_t n, bool inverse) {
    // bit-reversal permutation
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    const T sign = inverse ? T(1) : T(-1);
    for (size_t len = 2; len <= n; len <<= 1) {
        const size_t half = len >> 1;
        const double ang = (double)sign * 2.0 * svz::kPi / (double)len;
        const std::complex<T> wlen((T)std::cos(ang), (T)std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<T> w((T)1, (T)0);
            for (size_t j = 0; j < half; ++j) {
                const std::complex<T> u = a[i + j];
                const std::complex<T> v = a[i + j + half] * w;
                a[i + j]           = u + v;
                a[i + j + half]    = u - v;
                w *= wlen;
            }
        }
    }
}

}  // namespace fft_detail

// Complex forward/inverse FFT in place. Inverse applies 1/n scaling.
inline void cfft_forward(std::complex<double>* a, size_t n) {
    fft_detail::fft_core(a, n, false);
}
inline void cfft_inverse(std::complex<double>* a, size_t n) {
    fft_detail::fft_core(a, n, true);
    const double s = 1.0 / (double)n;
    for (size_t i = 0; i < n; ++i) a[i] *= s;
}

// Real FFT matching numpy.fft.rfft (unnormalized forward).
// out_complex2: (n/2+1) complex values as {re, im} pairs (2 floats/doubles).
inline void rfft_f32(const float* in, size_t n, float* out_complex2) {
    std::vector<std::complex<double>> buf(n);
    for (size_t i = 0; i < n; ++i) buf[i] = {(double)in[i], 0.0};
    cfft_forward(buf.data(), n);
    for (size_t k = 0; k <= n / 2; ++k) {
        out_complex2[2 * k]     = (float)buf[k].real();
        out_complex2[2 * k + 1] = (float)buf[k].imag();
    }
}
inline void rfft_f64(const double* in, size_t n, double* out_complex2) {
    std::vector<std::complex<double>> buf(n);
    for (size_t i = 0; i < n; ++i) buf[i] = {in[i], 0.0};
    cfft_forward(buf.data(), n);
    for (size_t k = 0; k <= n / 2; ++k) {
        out_complex2[2 * k]     = buf[k].real();
        out_complex2[2 * k + 1] = buf[k].imag();
    }
}

// Inverse real FFT matching numpy.fft.irfft: applies 1/n scaling.
inline void irfft_f32(const float* in_complex2, size_t n, float* out) {
    std::vector<std::complex<double>> buf(n, {0.0, 0.0});
    for (size_t k = 0; k <= n / 2; ++k) {
        buf[k] = {(double)in_complex2[2 * k], (double)in_complex2[2 * k + 1]};
    }
    for (size_t k = n / 2 + 1; k < n; ++k) {
        buf[k] = std::conj(buf[n - k]);
    }
    cfft_inverse(buf.data(), n);
    for (size_t i = 0; i < n; ++i) out[i] = (float)buf[i].real();
}
inline void irfft_f64(const double* in_complex2, size_t n, double* out) {
    std::vector<std::complex<double>> buf(n, {0.0, 0.0});
    for (size_t k = 0; k <= n / 2; ++k) {
        buf[k] = {in_complex2[2 * k], in_complex2[2 * k + 1]};
    }
    for (size_t k = n / 2 + 1; k < n; ++k) {
        buf[k] = std::conj(buf[n - k]);
    }
    cfft_inverse(buf.data(), n);
    for (size_t i = 0; i < n; ++i) out[i] = buf[i].real();
}

}  // namespace svz
