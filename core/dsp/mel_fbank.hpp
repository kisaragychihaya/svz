#pragma once

#include <cstddef>
#include <vector>

namespace svz {

// 80-bin Kaldi Fbank with utterance CMN, matching
// torchaudio.compliance.kaldi.fbank as ported in dsp_numpy.py.
// Input: 16 kHz mono waveform. Output: [n_frames x n_mels] row-major.
std::vector<float> kaldi_fbank(const float* wav_16k, size_t num_samples,
                               int num_mel_bins = 80, int sr = 16000);

}  // namespace svz
