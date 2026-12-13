import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

DELIVERY = Path(r"G:\我的云端硬盘\seed_vc_onnx_delivery")
sys.path.insert(0, str(DELIVERY / "examples_onnx"))
from dsp_numpy import kaldi_fbank, load_audio_mono, mel_spectrogram


def make_sess(p: Path, dml: bool, device_id: str = "0"):
    o = ort.SessionOptions()
    o.log_severity_level = 3
    if dml:
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        o.enable_mem_pattern = False
        return ort.InferenceSession(
            str(p),
            sess_options=o,
            providers=[("DmlExecutionProvider", {"device_id": device_id}), "CPUExecutionProvider"],
        )
    return ort.InferenceSession(str(p), sess_options=o, providers=["CPUExecutionProvider"])


def cos(a, b):
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))


def main():
    wav, _ = load_audio_mono(DELIVERY / "samples" / "trump_0.wav", target_sr=22050)
    mel = mel_spectrogram(
        wav[: 22050 * 3], n_fft=1024, num_mels=80, sampling_rate=22050, hop_size=256, win_size=1024
    )[None, :, :70]
    print("mel shape:", mel.shape, "range:", float(mel.min()), float(mel.max()))
    cases = [
        ("speaker", "fp32", {"fbank": kaldi_fbank(wav[: 16000 * 10], num_mel_bins=80, sr=16000)[None]}),
        ("hift_vocoder", "fp16", {"mel": mel}),
        ("hift_vocoder", "fp32", {"mel": mel}),
    ]
    for name, prec, feed in cases:
        p = DELIVERY / "models" / "realtime_v1" / f"{name}_{prec}.onnx"
        ref = make_sess(p, False).run(None, feed)
        for dev, did in [("rtx4060", "0"), ("intel_arc", "1")]:
            s = make_sess(p, True, did)
            outs = s.run(None, feed)
            for idx, (a, b) in enumerate(zip(outs, ref)):
                print(
                    f"{name}_{prec} [{dev:9s}] out{idx} shape={a.shape} "
                    f"cos={cos(a, b):.6f} max_err={np.max(np.abs(a - b)):.4e} std={b.std():.3f}"
                )


if __name__ == "__main__":
    main()
