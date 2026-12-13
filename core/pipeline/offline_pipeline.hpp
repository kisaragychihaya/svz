#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>

#include "pipeline/cfm_solver.hpp"
#include "pipeline/speaker_cache.hpp"
#include "svz_api.h"

namespace svz {

struct CancelToken {
    std::atomic<bool> cancelled{false};
};

// Offline file conversion (§4.4 OfflinePipeline): 10 s static buckets with
// 0.5 s overlap crossfade, progress callback and cooperative cancellation.
// Ported from examples_onnx/infer_offline_v2_ort.py.
svz_status_t offline_convert_file(
    SvzEngine&   engine,
    SpeakerData& speaker,
    const std::string& input_path,
    const std::string& output_path,
    const svz_vc_params_t& params,
    svz_progress_callback_t progress_cb,
    void* user_data,
    CancelToken* cancel);

}  // namespace svz
