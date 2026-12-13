#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "pipeline/engine_internal.hpp"

namespace svz {

struct CfmParams {
    int     steps   = 8;
    float   cfg_rate = 0.7f;
    uint64_t seed   = 42;
};

// Euler ODE loop for the DiT velocity-field estimator with classifier-free
// guidance (CFG batch=2: conditional + unconditional in a single dispatch).
// Ported from examples_onnx/infer_offline_v2_ort.py (sway sampling schedule).
class CfmSolver {
public:
    CfmSolver(SvzEngine& engine, CfmParams params);

    // prompt_x_cfg: [2, n_mels, total_frames] (row0 = mel, row1 = zeros)
    // style_cfg:    [2, style_dim]
    // cond_cfg:     [2, total_frames, cond_dim]
    // mask_cfg:     [2, 1, total_frames]
    // rng seeded per call site; returns x [1, n_mels, total_frames].
    std::vector<float> solve(const std::vector<float>& prompt_x_cfg,
                             const std::vector<float>& style_cfg,
                             const std::vector<float>& cond_cfg,
                             const std::vector<float>& mask_cfg,
                             std::mt19937_64& rng);

private:
    SvzEngine&   engine_;
    CfmParams    params_;
    int          n_mels_       = 80;
    int          total_frames_ = 0;
    int          prompt_frames_= 172;
};

}  // namespace svz
