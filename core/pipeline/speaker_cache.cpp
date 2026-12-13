#include "speaker_cache.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "dsp/audio_io.hpp"
#include "dsp/mel_fbank.hpp"
#include "dsp/resampler.hpp"
#include "dsp/stft.hpp"
#include "utils/logger.hpp"

namespace svz {

SpeakerData build_speaker(SvzEngine& engine, const float* pcm, size_t num_samples,
                          int sample_rate) {
    const Manifest& mf = engine.manifest;
    const int sr  = mf.sample_rate;
    const int sr_c = mf.content_sample_rate;
    const int hop = mf.hop_size;

    std::vector<float> wav22 = resample(pcm, num_samples, sample_rate, sr);

    // 1) style embedding from Kaldi Fbank of the first 10 s (16 kHz domain)
    std::vector<float> wav16 = resample(wav22.data(), wav22.size(), sr, sr_c);
    size_t fbank_samples = std::min(wav16.size(), (size_t)(sr_c * 10));
    std::vector<float> fbank = kaldi_fbank(wav16.data(), fbank_samples, mf.n_mels, sr_c);
    size_t fbank_frames = fbank.size() / mf.n_mels;

    auto style_out = run_session(*engine.sess_spk,
                                 {{"fbank", {1, (int64_t)fbank_frames, mf.n_mels}, fbank}});

    // 2) prompt cond: full-length content features through regulator_prompt
    const int content_wav_len = mf.content_wav_len;
    std::vector<float> cnt_in((size_t)content_wav_len, 0.0f);
    std::copy_n(wav16.data(), std::min(wav16.size(), (size_t)content_wav_len), cnt_in.begin());
    auto cnt_out = run_session(*engine.sess_cnt, {{"wav_16k", {1, content_wav_len}, cnt_in}});

    SpeakerData spk;
    spk.profile           = mf.profile;
    spk.n_mels            = mf.n_mels;
    spk.prompt_frames     = mf.prompt_frames;
    spk.total_dit_frames  = mf.total_dit_frames;
    spk.style_emb         = style_out[0].data;

    // regulator_prompt input name differs between profiles (v2: indices_wide
    // from quantized tokens; v1: content_feat). Bind by the session's actual
    // input name; int64 token indices are forwarded with their dtype intact.
    auto regp_inputs = input_names(*engine.sess_reg_p);
    std::string regp_in = regp_inputs.empty() ? "content_feat" : regp_inputs[0];
    NamedTensor fwd;
    fwd.name     = regp_in;
    fwd.shape    = cnt_out[0].shape;
    fwd.is_int64 = cnt_out[0].is_int64;
    if (fwd.is_int64) fwd.data_i64 = cnt_out[0].data_i64;
    else              fwd.data     = cnt_out[0].data;
    auto pc_out = run_session(*engine.sess_reg_p, {fwd});
    spk.prompt_cond = pc_out[0].data;
    // shape: [1, prompt_frames, C]
    if (pc_out[0].shape.size() == 3) {
        spk.cond_dim = (int)pc_out[0].shape[2];
    } else {
        throw std::runtime_error("regulator_prompt unexpected output shape");
    }

    // 3) prompt mel -> prompt_x [1, n_mels, total_dit_frames]
    const int prompt_samples = mf.prompt_frames * hop;
    std::vector<float> ref_prompt((size_t)prompt_samples, 0.0f);
    std::copy_n(wav22.data(), std::min(wav22.size(), (size_t)prompt_samples), ref_prompt.begin());
    MelBasis basis({mf.n_fft, hop, mf.win_size, mf.n_mels, sr, 0.0f, -1.0f});
    size_t mel_frames = 0;
    std::vector<float> prompt_mel = mel_spectrogram(ref_prompt.data(), ref_prompt.size(),
                                                    basis, &mel_frames);
    // prompt_mel is [n_mels, frames]; take the first prompt_frames columns
    spk.prompt_x.assign((size_t)mf.n_mels * mf.total_dit_frames, 0.0f);
    size_t take = std::min((size_t)mf.prompt_frames, mel_frames);
    for (int m = 0; m < mf.n_mels; ++m) {
        std::copy_n(&prompt_mel[(size_t)m * mel_frames], take,
                    &spk.prompt_x[(size_t)m * mf.total_dit_frames]);
    }
    return spk;
}

namespace {
constexpr char kMagic[8] = {'S', 'V', 'Z', 'S', 'P', 'K', '0', '1'};

template <typename T>
void write_pod(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template <typename T>
T read_pod(std::ifstream& f) {
    T v;
    f.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!f) throw std::runtime_error("svzspk: truncated file");
    return v;
}
void write_f32(std::ofstream& f, const std::vector<float>& v) {
    write_pod(f, (uint64_t)v.size());
    f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * sizeof(float)));
}
std::vector<float> read_f32(std::ifstream& f) {
    uint64_t n = read_pod<uint64_t>(f);
    std::vector<float> v((size_t)n);
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * sizeof(float)));
    if (!f) throw std::runtime_error("svzspk: truncated float array");
    return v;
}
}  // namespace

void speaker_save(const SpeakerData& spk, const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(kMagic, 8);
    write_pod<uint32_t>(f, 1);  // format version
    uint32_t plen = (uint32_t)spk.profile.size();
    write_pod(f, plen);
    f.write(spk.profile.data(), plen);
    write_pod(f, spk.n_mels);
    write_pod(f, spk.prompt_frames);
    write_pod(f, spk.total_dit_frames);
    write_pod(f, spk.cond_dim);
    write_f32(f, spk.style_emb);
    write_f32(f, spk.prompt_cond);
    write_f32(f, spk.prompt_x);
}

SpeakerData speaker_load(const std::string& path, const std::string& expected_profile) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, kMagic, 8) != 0) {
        throw std::runtime_error("not a .svzspk file");
    }
    uint32_t ver = read_pod<uint32_t>(f);
    if (ver != 1) throw std::runtime_error("unsupported .svzspk version");
    uint32_t plen = read_pod<uint32_t>(f);
    std::string profile(plen, '\0');
    f.read(profile.data(), plen);

    SpeakerData spk;
    spk.profile          = profile;
    spk.n_mels           = read_pod<int>(f);
    spk.prompt_frames    = read_pod<int>(f);
    spk.total_dit_frames = read_pod<int>(f);
    spk.cond_dim         = read_pod<int>(f);
    spk.style_emb        = read_f32(f);
    spk.prompt_cond      = read_f32(f);
    spk.prompt_x         = read_f32(f);

    if (!expected_profile.empty() && profile != expected_profile) {
        throw std::runtime_error(".svzspk profile '" + profile + "' does not match engine '" +
                                 expected_profile + "'");
    }
    return spk;
}

}  // namespace svz
