#include "ort_session_host.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#endif

#include <cstdlib>
#include <stdexcept>

#include "utils/logger.hpp"

namespace svz {

namespace {
// Provider EP entry points are resolved at runtime because the CPU import
// library has no EP symbols. Signatures mirror the actual exports in the
// EP-enabled onnxruntime.dll builds (provider_bridge_ort.cc @1.24):
//   DirectML / legacy-CUDA direct exports: (options, int device_id)
//   OpenVINO direct export:                (options, const char* device_type)
// The struct-pointer CUDA form (OrtCUDAProviderOptions) exists ONLY in the
// versioned API table (OrtApi::SessionOptionsAppendExecutionProvider_CUDA);
// passing a struct pointer to the legacy export misreads it as int device_id
// and gsl::narrow<int16_t> inside the provider throws "narrowing_error".
using AppendDmlFn = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions* options, int device_id);
using AppendCudaLegacyFn = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions* options, int device_id);
using AppendCudaFn = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions* options,
                                              const void* provider_options);
using AppendOpenVinoFn = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions* options,
                                                   const char* device_type);
using AppendOpenVinoV2Fn = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions* options,
                                                     const char* const* keys,
                                                     const char* const* values, size_t num);

// Layout mirror of OrtCUDAProviderOptions (onnxruntime_c_api.h @1.24.4, from
// the GPU zip headers — NOT the pre-1.24 layout: cudnn_conv_algo_search sits
// right after device_id, the legacy cudnn_conv_algo field is gone, and the
// tunable_op fields close the struct). The provider DLL reads fields by its
// own compiled layout; the trailing padding keeps a slightly newer build
// ABI-safe, and non-zero ctor defaults are spelled out explicitly.
struct CudaProviderOptionsMirror {
    int    device_id;                    // default 0
    int    cudnn_conv_algo_search;       // OrtCudnnConvAlgoSearch, default 0 (Exhaustive)
    size_t gpu_mem_limit;                // default SIZE_MAX — 0 breaks factory creation
    int    arena_extend_strategy;        // default 0 (kNextPowerOfTwo)
    int    do_copy_in_default_stream;    // default 1
    int    has_user_compute_stream;      // default 0
    void*  user_compute_stream;          // default nullptr
    void*  default_memory_arena_cfg;     // OrtArenaCfg*, default nullptr
    int    tunable_op_enable;            // default 0
    int    tunable_op_tuning_enable;     // default 0
    int    tunable_op_max_tuning_duration_ms;  // default 0
    int    reserved[16];
};

#ifdef _WIN32
HMODULE g_ort_module = nullptr;

HMODULE ort_module() {
    if (!g_ort_module) {
        g_ort_module = GetModuleHandleA("onnxruntime.dll");
    }
    return g_ort_module;
}

void* ort_symbol(const char* name) {
    HMODULE m = ort_module();
    return m ? reinterpret_cast<void*>(GetProcAddress(m, name)) : nullptr;
}
#else
void* g_ort_module = nullptr;

void* ort_module() {
    if (!g_ort_module) {
        Dl_info info{};
        if (dladdr(reinterpret_cast<const void*>(&OrtGetApiBase), &info) && info.dli_fname) {
            g_ort_module = dlopen(info.dli_fname, RTLD_NOLOAD | RTLD_LAZY);
            if (!g_ort_module) {
                g_ort_module = dlopen(info.dli_fname, RTLD_LAZY);
            }
        }
        if (!g_ort_module) {
            const char* names[] = {"libonnxruntime.so.1", "libonnxruntime.so"};
            for (const char* n : names) {
                g_ort_module = dlopen(n, RTLD_NOLOAD | RTLD_LAZY);
                if (g_ort_module) break;
            }
            for (const char* n : names) {
                if (g_ort_module) break;
                g_ort_module = dlopen(n, RTLD_LAZY);
            }
        }
    }
    return g_ort_module;
}

void* ort_symbol(const char* name) {
    void* m = ort_module();
    return m ? dlsym(m, name) : nullptr;
}
#endif

bool find_cuda_legacy_entry(AppendCudaLegacyFn* out) {
    auto fn = reinterpret_cast<AppendCudaLegacyFn>(
        ort_symbol("OrtSessionOptionsAppendExecutionProvider_CUDA"));
    if (!fn) return false;
    *out = fn;
    return true;
}

bool cuda_table_entry(AppendCudaFn* out) {
    // OrtCUDAProviderOptionsV2-era path: the struct form lives in the OrtApi
    // table only. Entry is null in builds without the CUDA EP.
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!api || !api->SessionOptionsAppendExecutionProvider_CUDA) return false;
    *out = reinterpret_cast<AppendCudaFn>(api->SessionOptionsAppendExecutionProvider_CUDA);
    return true;
}
}  // namespace

OrtSessionHost::OrtSessionHost() {
    env_ = std::make_shared<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "svz");
}

OrtSessionHost::~OrtSessionHost() = default;

svz_backend_t OrtSessionHost::init(const EngineConfig& cfg) {
    num_cpu_threads_ = cfg.num_cpu_threads;

    // Preference chain per svz_api.h (AUTO: CUDA -> DirectML -> CPU), with the
    // requested backend first. Symbol presence alone does not imply usability
    // (the DirectML build also exports the CUDA entry point, but its provider
    // DLL is absent), so each candidate gets a real probe append and we descend
    // the chain on failure.
    svz_backend_t chain[3];
    int n = 0;
    switch (cfg.backend) {
        case SVZ_BACKEND_AUTO:
        case SVZ_BACKEND_CUDA:
            chain[n++] = SVZ_BACKEND_CUDA;
#ifdef _WIN32
            chain[n++] = SVZ_BACKEND_DIRECTML;
#endif
            chain[n++] = SVZ_BACKEND_CPU;
            break;
        case SVZ_BACKEND_DIRECTML:
#ifdef _WIN32
            chain[n++] = SVZ_BACKEND_DIRECTML;
#else
            SVZ_LOG_WARN("DirectML backend is Windows-only; falling back to CPU");
#endif
            chain[n++] = SVZ_BACKEND_CPU;
            break;
        case SVZ_BACKEND_OPENVINO:
            chain[n++] = SVZ_BACKEND_OPENVINO;
            chain[n++] = SVZ_BACKEND_CPU;
            break;
        default:
            chain[n++] = SVZ_BACKEND_CPU;
            break;
    }

    for (int i = 0; i < n; ++i) {
        svz_backend_t b = chain[i];
        bool ok = false;
        if (b == SVZ_BACKEND_CUDA) {
            int dev = cfg.device_id < 0 ? 0 : cfg.device_id;
            Ort::SessionOptions probe;
            if (try_append_cuda(probe, dev)) {
                active_backend_   = SVZ_BACKEND_CUDA;
                active_device_id_ = dev;
                return active_backend_;
            }
        } else if (b == SVZ_BACKEND_DIRECTML) {
            int dev = cfg.device_id < 0 ? 0 : cfg.device_id;
            Ort::SessionOptions probe;
            probe.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            probe.DisableMemPattern();
            if (try_append_dml(probe, dev)) {
                active_backend_   = SVZ_BACKEND_DIRECTML;
                active_device_id_ = dev;
                return active_backend_;
            }
        } else if (b == SVZ_BACKEND_OPENVINO) {
            // Default device is "CPU": it compiles every subgraph in the model
            // set. The Intel GPU plugin rejected part of the speaker-encoder
            // graph on Arc iGPU (build 1.24.1 / OV 2025.4), and a compile
            // failure aborts engine creation, so GPU/NPU are opt-in via the
            // SVZ_OPENVINO_DEVICE env var (e.g. "GPU", "NPU", "MULTI:GPU,CPU").
            const char* env_dev = getenv("SVZ_OPENVINO_DEVICE");
            const char* dev = (env_dev && *env_dev) ? env_dev : "CPU";
            Ort::SessionOptions probe;
            if (try_append_openvino(probe, dev)) {
                active_backend_   = SVZ_BACKEND_OPENVINO;
                active_device_id_ = 0;
                openvino_device_  = dev;
                return active_backend_;
            }
        } else {  // SVZ_BACKEND_CPU
            active_backend_   = SVZ_BACKEND_CPU;
            active_device_id_ = 0;
            return active_backend_;
        }
        if (i == 0 && cfg.backend != SVZ_BACKEND_AUTO && b != SVZ_BACKEND_CPU) {
            SVZ_LOG_WARN("requested backend %d unavailable, falling back", (int)b);
        }
    }

    active_backend_   = SVZ_BACKEND_CPU;
    active_device_id_ = 0;
    return active_backend_;
}

bool OrtSessionHost::try_append_dml(Ort::SessionOptions& opts, int device_id) const {
#ifdef _WIN32
    auto fn = reinterpret_cast<AppendDmlFn>(
        ort_symbol("OrtSessionOptionsAppendExecutionProvider_DML"));
    if (!fn) return false;
    OrtStatus* st = fn(opts, device_id);
    if (st) {
        Ort::Status wrapper(st);
        SVZ_LOG_WARN("DmlExecutionProvider append failed: %s", wrapper.GetErrorMessage());
        return false;
    }
    return true;
#else
    (void)opts;
    (void)device_id;
    return false;
#endif
}

bool OrtSessionHost::try_append_cuda(Ort::SessionOptions& opts, int device_id) const {
    AppendCudaLegacyFn legacy = nullptr;
    if (find_cuda_legacy_entry(&legacy)) {
        OrtStatus* st = legacy(opts, device_id);
        if (st) {
            Ort::Status wrapper(st);
            SVZ_LOG_WARN("CUDAExecutionProvider append failed: %s", wrapper.GetErrorMessage());
            return false;
        }
        return true;
    }
    // Newer builds without the legacy export: the versioned table entry takes
    // the 1.24-layout OrtCUDAProviderOptions by pointer.
    AppendCudaFn table_fn = nullptr;
    if (!cuda_table_entry(&table_fn)) return false;
    CudaProviderOptionsMirror po{};
    po.device_id                 = device_id;
    po.gpu_mem_limit             = SIZE_MAX;  // ctor default; 0 = no GPU memory
    po.do_copy_in_default_stream = 1;         // ctor default
    OrtStatus* st = table_fn(opts, &po);
    if (st) {
        Ort::Status wrapper(st);
        SVZ_LOG_WARN("CUDAExecutionProvider append failed: %s", wrapper.GetErrorMessage());
        return false;
    }
    return true;
}

bool OrtSessionHost::try_append_openvino(Ort::SessionOptions& opts, const char* device_type) const {
    auto fn = reinterpret_cast<AppendOpenVinoFn>(
        ort_symbol("OrtSessionOptionsAppendExecutionProvider_OpenVINO"));
    if (fn) {
        OrtStatus* st = fn(opts, device_type);
        if (st) {
            Ort::Status wrapper(st);
            SVZ_LOG_WARN("OpenVINO EP append (%s) failed: %s", device_type, wrapper.GetErrorMessage());
            return false;
        }
        return true;
    }
    // Newer Intel builds only export the key/value form.
    auto fn2 = reinterpret_cast<AppendOpenVinoV2Fn>(
        ort_symbol("OrtSessionOptionsAppendExecutionProvider_OpenVINO_V2"));
    if (!fn2) return false;
    const char* keys[] = {"device_type"};
    const char* vals[] = {device_type};
    OrtStatus* st = fn2(opts, keys, vals, 1);
    if (st) {
        Ort::Status wrapper(st);
        SVZ_LOG_WARN("OpenVINO EP append (%s) failed: %s", device_type, wrapper.GetErrorMessage());
        return false;
    }
    return true;
}

void OrtSessionHost::append_cpu(Ort::SessionOptions&) const {
    // CPU is the default execution provider; nothing to append.
}

std::shared_ptr<Ort::Session> OrtSessionHost::create_session(const std::string& onnx_path) const {
    Ort::SessionOptions opts;
    opts.SetLogSeverityLevel(3);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (num_cpu_threads_ > 0) {
        opts.SetIntraOpNumThreads(num_cpu_threads_);
    }
    if (active_backend_ == SVZ_BACKEND_CUDA) {
        if (!try_append_cuda(opts, active_device_id_)) {
            SVZ_LOG_WARN("CUDA append failed at session creation; session will use CPU");
        }
    } else if (active_backend_ == SVZ_BACKEND_OPENVINO) {
        if (!try_append_openvino(opts, openvino_device_.c_str())) {
            SVZ_LOG_WARN("OpenVINO append failed at session creation; session will use CPU");
        }
    } else if (active_backend_ == SVZ_BACKEND_DIRECTML) {
        // DirectML requires sequential execution + disabled memory pattern
        // (plan §3.4.4) to avoid driver-level corruption on some GPUs.
        opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        opts.DisableMemPattern();
        if (!try_append_dml(opts, active_device_id_)) {
            SVZ_LOG_WARN("DML append failed at session creation; session will use CPU");
        }
    }
#ifdef _WIN32
    std::wstring wpath(onnx_path.begin(), onnx_path.end());
    return std::make_shared<Ort::Session>(*env_, wpath.c_str(), opts);
#else
    return std::make_shared<Ort::Session>(*env_, onnx_path.c_str(), opts);
#endif
}

}  // namespace svz
