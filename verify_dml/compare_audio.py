import sys
from pathlib import Path

import numpy as np
import soundfile as sf

DELIVERY = Path(r"G:\我的云端硬盘\seed_vc_onnx_delivery")
OUT = Path(__file__).parent / "outputs"


def metrics(wav: np.ndarray, sr: int) -> str:
    peak = float(np.max(np.abs(wav)))
    rms = float(np.sqrt(np.mean(wav**2)))
    dc = float(np.mean(wav))
    clip_ratio = float(np.mean(np.abs(wav) >= 0.998))
    has_nan = bool(np.isnan(wav).any() or np.isinf(wav).any())
    return f"dur={len(wav)/sr:.3f}s sr={sr} peak={peak:.4f} rms={rms:.4f} dc={dc:.2e} clip%={clip_ratio*100:.3f} nan={has_nan}"


def compare(name: str, a: np.ndarray, b: np.ndarray, sr: int):
    n = min(len(a), len(b))
    a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    err = a - b
    snr = 10.0 * np.log10(np.sum(b**2) / (np.sum(err**2) + 1e-12) + 1e-12)
    # Frame-wise correlation (50ms frames) to ignore tiny sample shifts
    win = sr // 20
    nf = n // win
    fa = a[: nf * win].reshape(nf, win)
    fb = b[: nf * win].reshape(nf, win)
    num = np.sum(fa * fb, axis=1)
    den = np.linalg.norm(fa, axis=1) * np.linalg.norm(fb, axis=1) + 1e-9
    fc = num / den
    active = (np.linalg.norm(fb, axis=1) > 0.05)
    mean_fc = float(np.mean(fc[active])) if active.any() else 0.0
    print(f"  vs T4 ref [{name}]: sample_cos={cos:.6f} SNR={snr:.2f}dB frame50ms_corr={mean_fc:.5f} (active_frames={int(active.sum())}/{nf})")


def mel_of(wav: np.ndarray, sr: int) -> np.ndarray:
    sys.path.insert(0, str(DELIVERY / "examples_onnx"))
    from dsp_numpy import mel_spectrogram

    n_fft, hop = (2048, 512) if sr > 30000 else (1024, 256)
    return mel_spectrogram(wav, n_fft=n_fft, num_mels=80, sampling_rate=sr, hop_size=hop, win_size=n_fft)


def compare_mel(name: str, a: np.ndarray, b: np.ndarray, sr: int):
    ma, mb = mel_of(a, sr), mel_of(b, sr)
    nf = min(ma.shape[1], mb.shape[1])
    ma, mb = ma[:, :nf], mb[:, :nf]
    cos = float(np.dot(ma.ravel(), mb.ravel()) / (np.linalg.norm(ma) * np.linalg.norm(mb) + 1e-12))
    mae = float(np.mean(np.abs(ma - mb)))
    # allow small frame shift (+-3 frames) for SOLA jitter
    best_cos, best_shift = -1.0, 0
    for sh in range(-3, 4):
        if sh >= 0:
            xa, xb = ma[:, sh:], mb[:, : nf - sh]
        else:
            xa, xb = ma[:, : nf + sh], mb[:, -sh:]
        c = float(np.dot(xa.ravel(), xb.ravel()) / (np.linalg.norm(xa) * np.linalg.norm(xb) + 1e-12))
        if c > best_cos:
            best_cos, best_shift = c, sh
    print(f"  mel [{name:22s}]: cos={cos:.5f} best_cos={best_cos:.5f} (shift={best_shift} frames) MAE={mae:.4f}")


def main():
    t4_rt, sr = sf.read(str(DELIVERY / "samples" / "out_rt_v1.wav"), dtype="float32")
    dml_rt, _ = sf.read(str(OUT / "sample_rt_v1_dml.wav"), dtype="float32")
    cpu_rt, _ = sf.read(str(OUT / "sample_rt_v1_cpu.wav"), dtype="float32")
    print("\n[realtime_v1 perceptual mel comparison]")
    print("  DML:", metrics(dml_rt, sr))
    compare_mel("DML vs T4", dml_rt, t4_rt, sr)
    compare_mel("CPU vs T4", cpu_rt, t4_rt, sr)
    compare_mel("DML vs CPU", dml_rt, cpu_rt, sr)

    t4_off, _ = sf.read(str(DELIVERY / "samples" / "out_off_v2.wav"), dtype="float32")
    dml_off32, _ = sf.read(str(OUT / "sample_off_v2_dml_fp32voc.wav"), dtype="float32")
    dml_off16, _ = sf.read(str(OUT / "sample_off_v2_dml_fp16voc.wav"), dtype="float32")
    print("\n[offline_v2 perceptual mel comparison]")
    print("  DML fp32voc:", metrics(dml_off32, sr))
    print("  DML fp16voc:", metrics(dml_off16, sr))
    compare_mel("DML_fp32voc vs T4", dml_off32, t4_off, sr)
    compare_mel("DML_fp16voc vs T4", dml_off16, t4_off, sr)
    compare_mel("DML_fp16 vs DML_fp32", dml_off16, dml_off32, sr)

    for p in sorted(OUT.glob("*.wav")):
        if "sample_" in p.name:
            continue
        wav, sr = sf.read(str(p), dtype="float32")
        print(f"\n[{p.name}] {metrics(wav, sr)}")


if __name__ == "__main__":
    main()
