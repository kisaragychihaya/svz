import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
from librosa.filters import mel as librosa_mel_fn

DELIVERY = Path(r"G:\我的云端硬盘\seed_vc_onnx_delivery")
HERE = Path(__file__).parent
sys.path.insert(0, str(DELIVERY / "examples_onnx"))
from dsp_numpy import kaldi_fbank, load_audio_mono, mel_spectrogram, save_audio


def make_sess(p: Path, device_id: str = "0", cpu: bool = False):
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    if cpu:
        return ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = False
    return ort.InferenceSession(
        str(p),
        sess_options=opts,
        providers=[("DmlExecutionProvider", {"device_id": device_id}), "CPUExecutionProvider"],
    )


def ep_summary(sess):
    from collections import Counter

    c = Counter()
    fb = Counter()
    for s in sess._sess.get_provider_graph_assignment_info():
        c[s.ep_name] += len(s.get_nodes())
        if s.ep_name != "DmlExecutionProvider":
            for n in s.get_nodes():
                fb[n.op_type] += 1
    return dict(c), dict(fb)


def whisper_mel_30s(wav_16k: np.ndarray) -> np.ndarray:
    n_fft, hop, n_mels = 400, 160, 80
    n_frames = 3000
    target_len = n_frames * hop
    if len(wav_16k) < target_len:
        y = np.pad(wav_16k, (0, target_len - len(wav_16k)))
    else:
        y = wav_16k[:target_len]
    pad = n_fft // 2
    y_pad = np.pad(y.astype(np.float32), (pad, pad), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(y_pad, n_fft)[::hop][: n_frames + 1]
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    spec = np.fft.rfft(frames * win[None, :], n=n_fft, axis=-1)[:-1]
    mag = np.sqrt(spec.real**2 + spec.imag**2 + 1e-12).astype(np.float32)
    mel_basis = librosa_mel_fn(sr=16000, n_fft=n_fft, n_mels=n_mels, fmin=0.0, fmax=8000.0).astype(np.float32)
    mel = mel_basis @ mag.T
    log_spec = np.log10(np.clip(mel, 1e-10, None))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.astype(np.float32)[None]


def bench(sess, feed, iters=5):
    out = sess.run(None, feed)
    sess.run(None, feed)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = sess.run(None, feed)
        ts.append((time.perf_counter() - t0) * 1000)
    nan = any(np.isnan(o).any() or np.isinf(o).any() for o in out if np.issubdtype(o.dtype, np.floating))
    return out, float(np.median(ts)), nan


def test_whisper_e2e(source: Path, target: Path, out_wav: Path, device_id: str = "0", steps: int = 8):
    mdir = DELIVERY / "models" / "offline_v1_whisper"
    manifest = json.loads((mdir / "manifest.json").read_text(encoding="utf-8"))
    sr, sr_c, hop = 22050, 16000, 256
    prompt_frames, chunk_frames, total_frames = 172, 862, 1034

    s_spk = make_sess(mdir / "speaker_fp32.onnx", device_id)
    s_cnt = make_sess(mdir / "content_fp16.onnx", device_id)
    s_reg = make_sess(mdir / "regulator_fp16.onnx", device_id)
    s_regp = make_sess(mdir / "regulator_prompt_fp16.onnx", device_id)
    s_dit = make_sess(mdir / "dit_estimator_fp16.onnx", device_id)
    s_voc = make_sess(mdir / "bigvgan_vocoder_fp32.onnx", device_id)

    ref22, _ = load_audio_mono(target, target_sr=sr)
    ref16, _ = load_audio_mono(target, target_sr=sr_c)
    fbank = kaldi_fbank(ref16[: sr_c * 10], num_mel_bins=80, sr=sr_c)[None]
    style = s_spk.run(None, {"fbank": fbank})[0]

    wmel_ref = whisper_mel_30s(ref16)
    cnt_ref = s_cnt.run(None, {"whisper_mel": wmel_ref})[0]
    prompt_cond = s_regp.run(None, {"content_feat": cnt_ref[:, :100, :]})[0]
    prompt_mel = mel_spectrogram(
        ref22[: prompt_frames * hop], n_fft=1024, num_mels=80, sampling_rate=sr, hop_size=hop, win_size=1024
    )[None, :, :prompt_frames]

    src22, _ = load_audio_mono(source, target_sr=sr)
    src16, _ = load_audio_mono(source, target_sr=sr_c)
    wmel_src = whisper_mel_30s(src16)
    cnt_src = s_cnt.run(None, {"whisper_mel": wmel_src})[0]
    chunk_cond = s_reg.run(None, {"content_feat": cnt_src[:, :500, :]})[0]

    prompt_x = np.zeros((1, 80, total_frames), dtype=np.float32)
    prompt_x[:, :, :prompt_frames] = prompt_mel
    prompt_x_cfg = np.concatenate([prompt_x, np.zeros_like(prompt_x)], axis=0)
    style_cfg = np.concatenate([style, np.zeros_like(style)], axis=0)
    cat_cond = np.concatenate([prompt_cond, chunk_cond], axis=1)
    cond_cfg = np.concatenate([cat_cond, np.zeros_like(cat_cond)], axis=0)
    valid_frames = min(chunk_frames, max(1, int(np.ceil(len(src22) / sr * 100))))
    mask_cfg = np.zeros((2, 1, total_frames), dtype=np.float32)
    mask_cfg[:, :, : prompt_frames + valid_frames] = 1.0

    rng = np.random.default_rng(42)
    t_span = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
    x = rng.standard_normal((1, 80, total_frames)).astype(np.float32)
    x[:, :, :prompt_frames] = 0.0

    t0 = time.perf_counter()
    for i in range(1, len(t_span)):
        t_cur = np.array([t_span[i - 1], t_span[i - 1]], dtype=np.float32)
        v = s_dit.run(
            None,
            {"x": np.concatenate([x, x]), "prompt_x": prompt_x_cfg, "t": t_cur, "cond": cond_cfg, "style": style_cfg, "mask": mask_cfg},
        )[0]
        v = 1.7 * v[:1] - 0.7 * v[1:]
        x = x + (t_span[i] - t_span[i - 1]) * v
        x[:, :, :prompt_frames] = 0.0
    dit_s = time.perf_counter() - t0

    vc_mel = x[:, :, prompt_frames:]
    valid_samples = min(chunk_frames * hop, int(round(len(src22))))
    wav = s_voc.run(None, {"mel": vc_mel})[0].reshape(-1)[:valid_samples]
    save_audio(out_wav, wav, sr)
    print(f"[offline_v1_whisper DML:{device_id}] steps={steps} dit={dit_s:.2f}s out={len(wav)/sr:.2f}s peak={np.max(np.abs(wav)):.4f} rms={np.sqrt(np.mean(wav**2)):.4f} -> {out_wav}", flush=True)


def smoke_svc_subgraphs():
    mdir = DELIVERY / "models" / "offline_v1_svc"
    rng = np.random.default_rng(42)
    cases = [
        ("rmvpe", "rmvpe_fp16.onnx", {"mel_128": rng.standard_normal((1, 128, 1024), dtype=np.float32)}),
        ("regulator", "regulator_fp16.onnx", {"content_feat": rng.standard_normal((1, 500, 768), dtype=np.float32), "f0": rng.uniform(100, 400, (1, 1000)).astype(np.float32)}),
        ("dit", "dit_estimator_fp16.onnx", {
            "x": rng.standard_normal((2, 128, 1033), dtype=np.float32),
            "prompt_x": rng.standard_normal((2, 128, 1033), dtype=np.float32),
            "t": np.full((2,), 0.5, dtype=np.float32),
            "cond": rng.standard_normal((2, 1033, 768), dtype=np.float32),
            "style": rng.standard_normal((2, 192), dtype=np.float32),
            "mask": np.ones((2, 1, 1033), dtype=np.float32),
        }),
        ("vocoder_fp16", "bigvgan_44k_vocoder_fp16.onnx", {"mel": rng.standard_normal((1, 128, 861), dtype=np.float32)}),
        ("vocoder_fp32", "bigvgan_44k_vocoder_fp32.onnx", {"mel": rng.standard_normal((1, 128, 861), dtype=np.float32)}),
    ]
    for name, fname, feed in cases:
        p = mdir / fname
        for dev, did in [("rtx4060", "0"), ("intel_arc", "1")]:
            try:
                sess = make_sess(p, did)
                assign, fb = ep_summary(sess)
                outs, ms, nan = bench(sess, feed, iters=3)
                print(f"[svc {name:12s} DML:{dev:8s}] {ms:8.2f} ms nan={nan} nodes={assign} fb={fb}", flush=True)
                del sess
            except BaseException as e:
                msg = f"{type(e).__name__}: {e}".encode("gbk", errors="replace").decode("gbk", errors="replace")
                print(f"[svc {name:12s} DML:{dev:8s}] FAILED: {msg[:200]}", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "whisper"):
        test_whisper_e2e(
            HERE / "audio" / "source_recording.wav",
            HERE / "audio" / "target_template.wav",
            HERE / "outputs" / "whisper_rec2tpl_rtx.wav",
            device_id="0",
            steps=8,
        )
        test_whisper_e2e(
            HERE / "audio" / "source_recording.wav",
            HERE / "audio" / "target_template.wav",
            HERE / "outputs" / "whisper_rec2tpl_arc.wav",
            device_id="1",
            steps=8,
        )
    if which in ("all", "svc"):
        smoke_svc_subgraphs()
