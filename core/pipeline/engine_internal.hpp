#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "backend/manifest_loader.hpp"
#include "backend/ort_session_host.hpp"
#include "onnxruntime_cxx_api.h"

namespace svz {

// Named tensor for session invocation: name -> flat data + shape.
// is_int64 selects the i64 storage (quantized token indices in V2 profiles).
struct NamedTensor {
    std::string              name;
    std::vector<int64_t>     shape;
    std::vector<float>       data;
    std::vector<int64_t>     data_i64;
    bool                     is_int64 = false;

    NamedTensor() = default;
    NamedTensor(std::string n, std::vector<int64_t> s, std::vector<float> d)
        : name(std::move(n)), shape(std::move(s)), data(std::move(d)) {}
};

// Runs a session binding NamedTensors by input name (order-insensitive).
// Input element types are taken from the model (float or int64); outputs keep
// their model dtype.
struct OrtValueOut {
    std::vector<int64_t> shape;
    std::vector<float>   data;
    std::vector<int64_t> data_i64;
    bool                 is_int64 = false;
};
std::vector<OrtValueOut> run_session(Ort::Session& sess,
                                     const std::vector<NamedTensor>& inputs);

std::vector<std::string> input_names(const Ort::Session& sess);
std::vector<std::string> output_names(const Ort::Session& sess);

// ---------------------------------------------------------------------------
// Engine internals shared by all pipelines (opaque across the C ABI).
// ---------------------------------------------------------------------------
struct SvzEngine {
    Manifest                      manifest;
    OrtSessionHost                host;
    std::shared_ptr<Ort::Session> sess_spk;
    std::shared_ptr<Ort::Session> sess_cnt;
    std::shared_ptr<Ort::Session> sess_reg;
    std::shared_ptr<Ort::Session> sess_reg_p;
    std::shared_ptr<Ort::Session> sess_dit;
    std::shared_ptr<Ort::Session> sess_voc;
    std::shared_ptr<Ort::Session> sess_rmvpe;

    svz_backend_t active_backend() const { return host.active_backend(); }
};

std::shared_ptr<SvzEngine> engine_from_handle(svz_engine_t e);

}  // namespace svz
