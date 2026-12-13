import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

DELIVERY = Path(r"G:\我的云端硬盘\seed_vc_onnx_delivery")
HERE = Path(__file__).parent
AUDIO = HERE / "audio"
OUT = HERE / "outputs"


def load_module(name: str, path: Path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_one(mod, model_dir: Path, source: Path, target: Path, output: Path, device_id: int, extra_argv):
    def create_session_dml(onnx_path: Path, providers):
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.enable_mem_pattern = False
        return ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=[("DmlExecutionProvider", {"device_id": str(device_id)}), "CPUExecutionProvider"],
        )

    mod.create_session = create_session_dml
    argv = [
        "--model-dir", str(model_dir),
        "--source", str(source),
        "--target", str(target),
        "--output", str(output),
        "--device", "dml",
    ] + extra_argv
    old_argv = sys.argv
    sys.argv = [mod.__file__] + argv
    t0 = time.perf_counter()
    try:
        mod.main()
    finally:
        sys.argv = old_argv
    wav, sr = sf.read(str(output), dtype="float32")
    return {
        "wall_s": round(time.perf_counter() - t0, 3),
        "dur_s": round(len(wav) / sr, 3),
        "sr": sr,
        "peak": round(float(np.max(np.abs(wav))), 4),
        "rms": round(float(np.sqrt(np.mean(wav**2))), 4),
        "nan": bool(np.isnan(wav).any() or np.isinf(wav).any()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rt = load_module("infer_rt", DELIVERY / "examples_onnx" / "infer_realtime_v1_ort.py")
    off = load_module("infer_off", DELIVERY / "examples_onnx" / "infer_offline_v2_ort.py")

    src_rec = AUDIO / "source_recording.wav"
    tgt_tpl = AUDIO / "target_template.wav"

    jobs = [
        ("rt_v1_rec2tpl_rtx", rt, DELIVERY / "models" / "realtime_v1", src_rec, tgt_tpl, 0, ["--steps", "8"]),
        ("rt_v1_tpl2rec_rtx", rt, DELIVERY / "models" / "realtime_v1", tgt_tpl, src_rec, 0, ["--steps", "8"]),
        ("rt_v1_rec2tpl_arc", rt, DELIVERY / "models" / "realtime_v1", src_rec, tgt_tpl, 1, ["--steps", "8"]),
        ("off_v2_rec2tpl_rtx_fp32voc", off, DELIVERY / "models" / "offline_v2", src_rec, tgt_tpl, 0, ["--steps", "25", "--vocoder-fp32"]),
        ("off_v2_rec2tpl_arc_fp32voc", off, DELIVERY / "models" / "offline_v2", src_rec, tgt_tpl, 1, ["--steps", "25", "--vocoder-fp32"]),
    ]

    results = {}
    for name, mod, mdir, src, tgt, did, extra in jobs:
        out_path = OUT / f"{name}.wav"
        print(f"\n>>> Running {name} (device_id={did}) ...", flush=True)
        try:
            info = run_one(mod, mdir, src, tgt, out_path, did, extra)
            rtf = info["wall_s"] / info["dur_s"]
            info["rtf_wall"] = round(rtf, 3)
            results[name] = info
            print(f"    OK: {info}", flush=True)
        except BaseException as e:
            msg = f"{type(e).__name__}: {e}".encode("gbk", errors="replace").decode("gbk", errors="replace")
            results[name] = {"error": msg}
            print(f"    FAILED: {msg}", flush=True)
        (HERE / "user_e2e_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
