#include "resampler.hpp"

#include <cmath>
#include <stdexcept>

#include <soxr.h>

namespace svz {

std::vector<float> resample(const float* wav, size_t num_samples, int orig_sr, int target_sr) {
    if (orig_sr == target_sr) {
        return std::vector<float>(wav, wav + num_samples);
    }
    if (!wav || num_samples == 0) {
        return {};
    }

    soxr_error_t err = nullptr;
    soxr_io_spec_t io_spec = soxr_io_spec(SOXR_FLOAT32_I, SOXR_FLOAT32_I);
    soxr_quality_spec_t q_spec = soxr_quality_spec(SOXR_HQ, 0);
    soxr_t rs = soxr_create((double)orig_sr, (double)target_sr, 1, &err,
                            &io_spec, &q_spec, nullptr);
    if (!rs) {
        throw std::runtime_error(std::string("soxr_create failed: ") +
                                 (err ? soxr_strerror(err) : "unknown"));
    }

    size_t out_cap = (size_t)std::ceil((double)num_samples * target_sr / orig_sr) + 8;
    std::vector<float> out(out_cap, 0.0f);

    size_t idone = 0, odone_total = 0;
    size_t odone = 0;
    soxr_process(rs, wav, num_samples, &idone, out.data(), out_cap, &odone);
    odone_total += odone;
    // Flush remaining internal samples.
    if (odone_total < out_cap) {
        size_t odone2 = 0, idone2 = 0;
        soxr_process(rs, nullptr, 0, &idone2, out.data() + odone_total,
                     out_cap - odone_total, &odone2);
        odone_total += odone2;
    }
    soxr_delete(rs);
    out.resize(odone_total);
    return out;
}

}  // namespace svz
