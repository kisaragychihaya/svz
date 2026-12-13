#include "cfm_solver.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "dsp/dsp_common.hpp"

namespace svz {

CfmSolver::CfmSolver(SvzEngine& engine, CfmParams params)
    : engine_(engine), params_(params) {
    const Manifest& mf = engine_.manifest;
    n_mels_        = mf.n_mels;
    total_frames_  = mf.total_dit_frames;
    prompt_frames_ = mf.prompt_frames;
    if (total_frames_ <= 0 || n_mels_ <= 0) {
        throw std::runtime_error("CFM solver: invalid dit frame configuration");
    }
}

std::vector<float> CfmSolver::solve(const std::vector<float>& prompt_x_cfg,
                                    const std::vector<float>& style_cfg,
                                    const std::vector<float>& cond_cfg,
                                    const std::vector<float>& mask_cfg,
                                    std::mt19937_64& rng) {
    const int64_t T = total_frames_;
    const int64_t M = n_mels_;
    const int64_t P = prompt_frames_;

    // Sway sampling: t_i = 1 - cos(pi/2 * i/steps), matching the reference.
    const int steps = std::max(1, params_.steps);
    std::vector<float> t_span(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        double t = (double)i / (double)steps;
        t_span[i] = (float)(1.0 - std::cos(svz::kPi / 2.0 * t));
    }

    // x ~ N(0, I) on [1, M, T]; prompt region zeroed.
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t)M * T);
    for (auto& v : x) v = nd(rng);
    for (int64_t m = 0; m < M; ++m) {
        std::fill_n(&x[(size_t)m * T], P, 0.0f);
    }

    std::vector<float> x_cfg((size_t)2 * M * T);
    std::vector<float> t_vec(2, 0.0f);

    for (int s = 1; s <= steps; ++s) {
        const float t_cur  = t_span[s - 1];
        const float dt     = t_span[s] - t_span[s - 1];
        t_vec[0] = t_cur;
        t_vec[1] = t_cur;
        std::copy(x.begin(), x.end(), x_cfg.begin());
        std::copy(x.begin(), x.end(), x_cfg.begin() + (size_t)M * T);

        const int64_t C = (int64_t)(cond_cfg.size() / ((size_t)2 * T));
        auto v_out = run_session(*engine_.sess_dit,
                                 {{"x",       {2, M, T}, x_cfg},
                                  {"prompt_x",{2, M, T}, prompt_x_cfg},
                                  {"t",       {2}, t_vec},
                                  {"cond",    {2, T, C}, cond_cfg},
                                  {"style",   {2, (int64_t)style_cfg.size() / 2}, style_cfg},
                                  {"mask",    {2, 1, T}, mask_cfg}});
        const std::vector<float>& v_both = v_out[0].data;
        if ((int64_t)v_both.size() != 2 * M * T) {
            throw std::runtime_error("CFM solver: unexpected dit output size");
        }
        const float cfg = params_.cfg_rate;
        const float* v_cond   = v_both.data();
        const float* v_uncond = v_both.data() + (size_t)M * T;
        for (int64_t i = 0; i < M * T; ++i) {
            x[(size_t)i] += dt * ((1.0f + cfg) * v_cond[i] - cfg * v_uncond[i]);
        }
        for (int64_t m = 0; m < M; ++m) {
            std::fill_n(&x[(size_t)m * T], P, 0.0f);
        }
    }
    return x;
}

}  // namespace svz
