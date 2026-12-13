"""Generate golden DSP tensors for tests/test_dsp_alignment.cpp.

Uses the delivery package's reference dsp_numpy.py implementations so the C++
port is compared against the exact same algorithms (librosa/soxr/pocketfft
equivalents). Outputs flat .bin float32 + .json shape sidecars.
"""
import json
import sys
from pathlib import Path

import numpy as np

DELIVERY_EXAMPLES = Path(r"G:\我的云端硬盘\seed_vc_onnx_delivery\examples_onnx")
sys.path.insert(0, str(DELIVERY_EXAMPLES))

from dsp_numpy import kaldi_fbank, load_audio_mono, mel_spectrogram, resample_audio  # noqa: E402

OUT = Path(__file__).parent / "golden"
OUT.mkdir(parents=True, exist_ok=True)

SRC = Path(__file__).parent / "audio" / "source_recording.wav"
TGT = Path(__file__).parent / "audio" / "target_template.wav"


def save(name: str, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    arr.tofile(OUT / f"{name}.bin")
    (OUT / f"{name}.json").write_text(
        json.dumps({"shape": list(arr.shape), "dtype": "float32"}), encoding="utf-8"
    )
    print(f"  {name}: shape={arr.shape} range=({arr.min():.4f},{arr.max():.4f})")


def main() -> None:
    print("generating golden tensors ->", OUT)

    src48, _ = load_audio_mono(SRC)  # 48 kHz
    src48_1s = src48[:48000]
    save("resample_src48k", src48_1s)

    r_48_22 = resample_audio(src48_1s, 48000, 22050)
    save("resample_48k_22050", r_48_22)

    tgt48, _ = load_audio_mono(TGT)  # 48 kHz
    tgt22 = resample_audio(tgt48, 48000, 22050)
    src22_2s = tgt22[:44100]
    save("resample_src22050", src22_2s)

    r_22_16 = resample_audio(src22_2s, 22050, 16000)
    save("resample_22050_16k", r_22_16)

    prompt = src22_2s[: 172 * 256]
    save("mel_src22050", prompt)
    mel = mel_spectrogram(prompt, n_fft=1024, num_mels=80, sampling_rate=22050,
                          hop_size=256, win_size=1024)
    print(f"  mel frames={mel.shape[1]} (expect 172)")
    save("mel_prompt", mel)

    save("fbank_src16k", r_22_16)
    fbank = kaldi_fbank(r_22_16, num_mel_bins=80, sr=16000)
    print(f"  fbank frames={fbank.shape[0]}")
    save("fbank", fbank)


if __name__ == "__main__":
    main()
