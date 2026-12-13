#ifndef SVZ_API_H
#define SVZ_API_H

#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
  #ifdef SVZ_EXPORTS
    #define SVZ_API __declspec(dllexport)
  #else
    #define SVZ_API __declspec(dllimport)
  #endif
#else
  #define SVZ_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define SVZ_API_VERSION 0x00010000u  /* 1.0.0 */

typedef enum svz_status_t {
    SVZ_OK                     = 0,
    SVZ_ERR_INVALID_ARG        = -1,
    SVZ_ERR_OUT_OF_MEMORY      = -2,
    SVZ_ERR_IO                 = -3,
    SVZ_ERR_MODEL_LOAD         = -4,
    SVZ_ERR_BACKEND_INIT       = -5,
    SVZ_ERR_RUNTIME            = -6,
    SVZ_ERR_CANCELLED          = -7,
    SVZ_ERR_VERSION_MISMATCH   = -8,
    SVZ_ERR_BUSY               = -9
} svz_status_t;

typedef enum svz_backend_t {
    SVZ_BACKEND_AUTO      = 0,  /* CUDA(若可用) -> DirectML/CoreML -> CPU */
    SVZ_BACKEND_DIRECTML  = 1,  /* Windows N/A/I 跨显卡 */
    SVZ_BACKEND_CUDA      = 2,  /* NVIDIA CUDA EP */
    SVZ_BACKEND_TENSORRT  = 3,  /* NVIDIA TensorRT EP */
    SVZ_BACKEND_COREML    = 4,  /* macOS Apple Silicon */
    SVZ_BACKEND_OPENVINO  = 5,  /* Intel OpenVINO */
    SVZ_BACKEND_CPU       = 6   /* 纯 CPU 兜底 */
} svz_backend_t;

typedef enum svz_precision_t {
    SVZ_PREC_AUTO = 0,
    SVZ_PREC_FP16 = 1,
    SVZ_PREC_FP32 = 2,
    SVZ_PREC_INT8 = 3
} svz_precision_t;

typedef enum svz_log_level_t {
    SVZ_LOG_TRACE = 0,
    SVZ_LOG_INFO  = 1,
    SVZ_LOG_WARN  = 2,
    SVZ_LOG_ERROR = 3
} svz_log_level_t;

/* 不透明句柄 */
typedef struct svz_engine_s*       svz_engine_t;
typedef struct svz_speaker_s*      svz_speaker_t;
typedef struct svz_stream_s*       svz_stream_t;
typedef struct svz_cancel_token_s* svz_cancel_token_t;

/* 设备信息 */
typedef struct svz_device_info_t {
    uint32_t      struct_size;
    int32_t       device_id;          /* 传给 engine_config.device_id */
    svz_backend_t recommended_backend;
    uint32_t      vendor_id;          /* 0x10DE=NV, 0x1002=AMD, 0x8086=Intel */
    uint64_t      dedicated_vram_bytes;
    int32_t       is_integrated;      /* 1=核显, 0=独显 */
    char          name[128];          /* UTF-8 显卡名称 */
} svz_device_info_t;

/* 引擎配置 */
typedef struct svz_engine_config_t {
    uint32_t        struct_size;
    uint32_t        api_version;
    const char*     model_dir;        /* UTF-8，含 manifest.json 的目录 */
    svz_backend_t   backend;
    svz_precision_t precision;
    int32_t         device_id;        /* -1 表示自动选择最优独立显卡 */
    int32_t         num_cpu_threads;  /* 0 表示自动 */
    int32_t         enable_warmup;    /* 1=加载后立即预热静态图 */
} svz_engine_config_t;

/* 实时流配置（建流时确定） */
typedef struct svz_stream_config_t {
    uint32_t struct_size;
    int32_t  input_sample_rate;       /* 例如 48000 / 44100 / 16000 */
    int32_t  output_sample_rate;      /* 例如 48000 / 22050 */
    int32_t  block_ms;                /* 推理步长，推荐 80~150ms */
    int32_t  lookahead_ms;            /* 前瞻缓冲，推荐 40~80ms */
    int32_t  sola_search_ms;          /* SOLA 相位搜索窗口，推荐 12~20ms */
} svz_stream_config_t;

/* 实时/离线推理可调参数（支持运行时热更新） */
typedef struct svz_vc_params_t {
    uint32_t struct_size;
    int32_t  diffusion_steps;         /* 实时 4~10，离线 15~30 */
    float    cfg_rate;                /* 默认 0.7 */
    float    pitch_shift_semitones;   /* 半音移调 [-12.0, +12.0] */
    float    silence_threshold_db;    /* 静音门限，如 -55.0；<= -90 关闭 */
    float    dry_wet_mix;             /* 0.0=纯干声直通, 1.0=100%变声 */
    int32_t  bypass;                  /* 1=旁路直通 */
} svz_vc_params_t;

/* 实时性能监控指标（供 GUI 状态栏显示） */
typedef struct svz_stream_metrics_t {
    uint32_t struct_size;
    float    last_infer_ms;           /* 最近一次单块推理耗时 */
    float    avg_rtf;                 /* 滑动平均实时率 (<1.0 表示可实时) */
    float    algo_latency_ms;         /* 当前算法理论延迟 */
    uint64_t processed_blocks;
    uint64_t underrun_count;          /* 输出欠载次数 */
} svz_stream_metrics_t;

/* 回调类型 */
typedef void (*svz_log_callback_t)(svz_log_level_t level, const char* msg, void* user_data);
typedef void (*svz_progress_callback_t)(float progress_0_to_1, const char* stage, void* user_data);

/* --- 基础与设备枚举 --- */
SVZ_API uint32_t    svz_get_api_version(void);
SVZ_API const char* svz_get_last_error(void);
SVZ_API void        svz_set_log_callback(svz_log_callback_t cb, void* user_data);

SVZ_API svz_status_t svz_enumerate_devices(
    svz_device_info_t* out_devices,
    uint32_t           max_count,
    uint32_t*          out_count
);

/* --- 引擎生命周期 --- */
SVZ_API void          svz_engine_default_config(svz_engine_config_t* out_cfg);
SVZ_API svz_status_t  svz_engine_create(const svz_engine_config_t* cfg, svz_engine_t* out_engine);
SVZ_API void          svz_engine_destroy(svz_engine_t engine);
SVZ_API svz_backend_t svz_engine_get_active_backend(svz_engine_t engine);

/* --- 音色特征提取与缓存 --- */
SVZ_API svz_status_t svz_speaker_create_from_pcm(
    svz_engine_t   engine,
    const float*   pcm_mono,
    size_t         num_samples,
    int32_t        sample_rate,
    svz_speaker_t* out_speaker
);
SVZ_API svz_status_t svz_speaker_create_from_file(
    svz_engine_t   engine,
    const char*    audio_path_utf8,
    svz_speaker_t* out_speaker
);
SVZ_API svz_status_t svz_speaker_save_cache(svz_speaker_t speaker, const char* cache_path_utf8);
SVZ_API svz_status_t svz_speaker_load_cache(
    svz_engine_t   engine,
    const char*    cache_path_utf8,
    svz_speaker_t* out_speaker
);
SVZ_API void         svz_speaker_destroy(svz_speaker_t speaker);

/* --- 实时流式变声 --- */
SVZ_API void         svz_stream_default_config(svz_stream_config_t* out_cfg);
SVZ_API void         svz_vc_default_params(svz_vc_params_t* out_params);
SVZ_API svz_status_t svz_stream_create(
    svz_engine_t               engine,
    svz_speaker_t              initial_speaker,
    const svz_stream_config_t* cfg,
    const svz_vc_params_t*     params,
    svz_stream_t*              out_stream
);
SVZ_API svz_status_t svz_stream_set_speaker(svz_stream_t stream, svz_speaker_t speaker);
SVZ_API svz_status_t svz_stream_update_params(svz_stream_t stream, const svz_vc_params_t* params);
SVZ_API svz_status_t svz_stream_push_pcm(svz_stream_t stream, const float* pcm_mono, size_t num_samples);
SVZ_API size_t       svz_stream_available_samples(svz_stream_t stream);
SVZ_API svz_status_t svz_stream_pop_pcm(
    svz_stream_t stream,
    float*       out_pcm_mono,
    size_t       max_samples,
    size_t*      out_read_samples
);
SVZ_API svz_status_t svz_stream_reset(svz_stream_t stream);
SVZ_API svz_status_t svz_stream_get_metrics(svz_stream_t stream, svz_stream_metrics_t* out_metrics);
SVZ_API void         svz_stream_destroy(svz_stream_t stream);

/* --- 离线任务取消令牌与文件/PCM 转换 --- */
SVZ_API svz_status_t svz_cancel_token_create(svz_cancel_token_t* out_token);
SVZ_API void         svz_cancel_token_cancel(svz_cancel_token_t token);
SVZ_API void         svz_cancel_token_destroy(svz_cancel_token_t token);

SVZ_API svz_status_t svz_offline_convert_file(
    svz_engine_t            engine,
    svz_speaker_t           speaker,
    const char*             input_path_utf8,
    const char*             output_path_utf8,
    const svz_vc_params_t*  params,
    svz_progress_callback_t progress_cb,
    void*                   user_data,
    svz_cancel_token_t      cancel_token
);

#ifdef __cplusplus
}
#endif

#endif /* SVZ_API_H */
