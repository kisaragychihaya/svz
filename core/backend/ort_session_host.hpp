#pragma once

#include <memory>
#include <string>
#include <vector>

#include "onnxruntime_cxx_api.h"
#include "svz_api.h"

namespace svz {

struct EngineConfig {
    svz_backend_t backend = SVZ_BACKEND_AUTO;
    int           device_id = -1;
    int           num_cpu_threads = 0;
    bool          enable_warmup = true;
};

// One Ort::Session wrapper with helpers to run by (ordered) input vectors.
class OrtSessionHost {
public:
    OrtSessionHost();
    ~OrtSessionHost();

    OrtSessionHost(const OrtSessionHost&)            = delete;
    OrtSessionHost& operator=(const OrtSessionHost&) = delete;

    // Route according to cfg.backend; returns the backend that was activated.
    svz_backend_t init(const EngineConfig& cfg);

    std::shared_ptr<Ort::Session> create_session(const std::string& onnx_path) const;
    svz_backend_t                 active_backend() const { return active_backend_; }
    int                           active_device_id() const { return active_device_id_; }

private:
    svz_backend_t resolve_auto() const;
    bool          try_append_dml(Ort::SessionOptions& opts, int device_id) const;
    bool          try_append_cuda(Ort::SessionOptions& opts, int device_id) const;
    bool          try_append_openvino(Ort::SessionOptions& opts, const char* device_type) const;
    void          append_cpu(Ort::SessionOptions& opts) const;

    std::shared_ptr<Ort::Env>     env_;
    svz_backend_t                 active_backend_  = SVZ_BACKEND_CPU;
    int                           active_device_id_ = 0;
    int                           num_cpu_threads_  = 0;
    std::string                   openvino_device_;  // resolved OpenVINO device ("GPU"/"CPU"/env)
};

}  // namespace svz
