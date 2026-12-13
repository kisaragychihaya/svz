#pragma once

#include <cstddef>
#include <vector>

namespace svz {

// High-quality one-shot resample (libsoxr, SOXR_HQ quality) matching
// librosa.resample(res_type="soxr_hq") used by the reference scripts.
// Returns target-rate float32 mono samples.
std::vector<float> resample(const float* wav, size_t num_samples, int orig_sr, int target_sr);

}  // namespace svz
