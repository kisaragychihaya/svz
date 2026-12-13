#pragma once

#include "dsp_common.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace svz {

// Raised-cosine overlap crossfade for offline bucketed chunks.
// Matches dsp_numpy.crossfade_chunks: fade windows follow numpy.linspace with
// endpoint=True over [0, pi/2] / [pi/2, 0].
inline std::vector<float> crossfade_chunks(const std::vector<float>& prev_tail,
                                           const std::vector<float>& cur_chunk,
                                           size_t overlap) {
    std::vector<float> out = cur_chunk;
    size_t n = std::min(overlap, std::min(prev_tail.size(), cur_chunk.size()));
    if (n == 1) {
        out[0] = prev_tail.back();
        return out;
    }
    for (size_t i = 0; i < n; ++i) {
        double ang = (double)i * (svz::kPi / 2.0) / (double)(n - 1);
        double fade_out = std::cos(ang);
        double fade_in  = std::cos(svz::kPi / 2.0 - ang);
        fade_out *= fade_out;
        fade_in *= fade_in;
        out[i] = (float)(cur_chunk[i] * fade_in + prev_tail[prev_tail.size() - n + i] * fade_out);
    }
    return out;
}

// Synchronized Overlap-Add (SOLA) phase alignment + raised-cosine crossfade.
// Matches dsp_numpy.sola_crossfade (normalized cross-correlation, sin^2 fade).
inline std::vector<float> sola_crossfade(std::vector<float>& sola_buffer,
                                         const std::vector<float>& infer_wav,
                                         size_t block_samples,
                                         size_t sola_search_samples) {
    const size_t overlap = sola_buffer.size();
    size_t conv_len = std::min(overlap + sola_search_samples, infer_wav.size());
    std::vector<float> conv_in(infer_wav.begin(), infer_wav.begin() + conv_len);

    size_t best_off = 0;
    double best_v = -1e30;
    if (overlap > 0 && conv_len >= overlap) {
        size_t n_pos = conv_len - overlap + 1;
        for (size_t p = 0; p < n_pos; ++p) {
            double nom = 0.0, den = 0.0;
            for (size_t i = 0; i < overlap; ++i) {
                double a = conv_in[p + i];
                nom += a * (double)sola_buffer[i];
                den += a * a;
            }
            double v = nom / std::sqrt(den + 1e-8);
            if (v > best_v) {
                best_v   = v;
                best_off = p;
            }
        }
    }

    std::vector<float> aligned(infer_wav.begin() + best_off, infer_wav.end());
    if (overlap == 1) {
        if (!aligned.empty()) aligned[0] = sola_buffer[0];
    } else {
        for (size_t i = 0; i < overlap && i < aligned.size(); ++i) {
            double fade_in = std::sin((double)i * (svz::kPi / 2.0) / (double)(overlap - 1));
            fade_in *= fade_in;
            double fade_out = 1.0 - fade_in;
            aligned[i] = (float)(aligned[i] * fade_in + sola_buffer[i] * fade_out);
        }
    }
    std::vector<float> next_buf;
    if (block_samples < aligned.size()) {
        next_buf.assign(aligned.begin() + block_samples,
                        aligned.begin() + std::min(block_samples + overlap, aligned.size()));
    }
    sola_buffer = next_buf;
    aligned.resize(std::min(block_samples, aligned.size()));
    return aligned;
}

}  // namespace svz
