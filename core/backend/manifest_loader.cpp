#include "manifest_loader.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

#include "nlohmann/json.hpp"
#include "sha256.hpp"

namespace svz {
namespace nl = nlohmann;

void from_json(const nl::json& j, ModelEntry& m) {
    j.at("file").get_to(m.file);
    if (j.contains("sha256")) j.at("sha256").get_to(m.sha256);
    if (j.contains("size_bytes")) j.at("size_bytes").get_to(m.size_bytes);
    if (j.contains("input_samples")) j.at("input_samples").get_to(m.input_samples);
    if (j.contains("output_frames")) j.at("output_frames").get_to(m.output_frames);
    if (j.contains("input_frames")) j.at("input_frames").get_to(m.input_frames);
    if (j.contains("cfg_batch")) j.at("cfg_batch").get_to(m.cfg_batch);
    if (j.contains("outputs_istft_spec")) j.at("outputs_istft_spec").get_to(m.outputs_istft_spec);
    if (j.contains("istft_n_fft")) j.at("istft_n_fft").get_to(m.istft_n_fft);
    if (j.contains("istft_hop_len")) j.at("istft_hop_len").get_to(m.istft_hop_len);
}

Manifest load_manifest(const std::string& model_dir, bool check_sha256) {
    std::ifstream f(model_dir + "/manifest.json");
    if (!f) throw std::runtime_error("manifest.json not found in " + model_dir);
    std::stringstream ss;
    ss << f.rdbuf();
    nl::json j = nl::json::parse(ss.str());

    Manifest mf;
    mf.model_dir = model_dir;
    j.at("schema_version").get_to(mf.schema_version);
    j.at("profile").get_to(mf.profile);
    j.at("sample_rate").get_to(mf.sample_rate);
    j.at("content_sample_rate").get_to(mf.content_sample_rate);
    j.at("hop_size").get_to(mf.hop_size);
    j.at("n_fft").get_to(mf.n_fft);
    j.at("win_size").get_to(mf.win_size);
    j.at("n_mels").get_to(mf.n_mels);

    auto sh = j.at("static_shapes");
    mf.static_shapes_enabled = sh.value("enabled", false);
    mf.prompt_frames = sh.value("prompt_frames", 172);
    mf.chunk_frames = sh.value("chunk_frames", 0);
    mf.context_frames = sh.value("context_frames", 0);
    mf.total_dit_frames = sh.value("total_dit_frames", 0);
    mf.content_wav_len = sh.value("content_wav_len", 0);
    mf.content_frames = sh.value("content_frames", 0);
    mf.stream_content_frames = sh.value("stream_content_frames", 0);
    if (sh.contains("offline_bucket_seconds")) {
        sh.at("offline_bucket_seconds").get_to(mf.offline_bucket_seconds);
    }

    auto d = j.at("defaults");
    mf.default_diffusion_steps = d.value("diffusion_steps", 8);
    mf.default_cfg_rate = d.value("cfg_rate", 0.7f);
    mf.default_solver = d.value("solver", "euler");

    for (auto& [key, val] : j.at("models").items()) {
        if (val.is_null()) continue;
        mf.models[key] = val.get<ModelEntry>();
    }

    if (check_sha256) {
        for (auto& [key, m] : mf.models) {
            if (m.sha256.empty()) continue;
            std::string path = model_dir + "/" + m.file;
            std::string actual = sha256_hex_file(path);
            if (actual != m.sha256) {
                throw std::runtime_error("SHA256 mismatch for " + key + " (" + m.file +
                                         "): expected " + m.sha256 + ", got " + actual);
            }
        }
    }
    return mf;
}

}  // namespace svz
