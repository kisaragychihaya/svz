#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "svz_api.h"

namespace svz {

struct ModelEntry {
    std::string file;
    std::string sha256;
    uint64_t    size_bytes = 0;
    int         input_samples  = 0;   // content
    int         output_frames  = 0;   // content / regulator
    int         input_frames   = 0;   // regulator
    int         cfg_batch      = 2;   // dit
    bool        outputs_istft_spec = false;  // vocoder
    int         istft_n_fft    = 16;
    int         istft_hop_len  = 4;
};

struct Manifest {
    int         schema_version = 0;
    std::string profile;
    int         sample_rate        = 22050;
    int         content_sample_rate = 16000;
    int         hop_size           = 256;
    int         n_fft              = 1024;
    int         win_size           = 1024;
    int         n_mels             = 80;
    bool        static_shapes_enabled = false;
    int         prompt_frames      = 172;
    int         chunk_frames       = 0;
    int         context_frames     = 0;
    int         total_dit_frames   = 0;
    int         content_wav_len    = 0;
    int         content_frames     = 0;
    int         stream_content_frames = 0;
    std::vector<int> offline_bucket_seconds;
    int         default_diffusion_steps = 8;
    float       default_cfg_rate     = 0.7f;
    std::string default_solver       = "euler";
    std::map<std::string, ModelEntry> models;  // content/speaker/regulator/regulator_prompt/dit/vocoder/rmvpe/ar_*

    std::string model_dir;
};

// Parse manifest.json from model_dir. Verifies SHA256 when check_sha256=true.
Manifest load_manifest(const std::string& model_dir, bool check_sha256);

}  // namespace svz
