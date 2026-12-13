import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODEL = Path(r"G:\我的云端硬盘\seed_vc_onnx_delivery\models\realtime_v1\dit_estimator_fp16.onnx")


def main():
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = False
    sess = ort.InferenceSession(
        str(MODEL),
        sess_options=opts,
        providers=[("DmlExecutionProvider", {"device_id": "0"}), "CPUExecutionProvider"],
    )
    rng = np.random.default_rng(0)
    feed = {
        "x": rng.standard_normal((2, 80, 242), dtype=np.float32),
        "prompt_x": rng.standard_normal((2, 80, 242), dtype=np.float32),
        "t": np.full((2,), 0.5, dtype=np.float32),
        "cond": rng.standard_normal((2, 242, 384), dtype=np.float32),
        "style": rng.standard_normal((2, 192), dtype=np.float32),
        "mask": np.ones((2, 1, 242), dtype=np.float32),
    }
    for _ in range(3):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(20):
        sess.run(None, feed)
    base_ms = (time.perf_counter() - t0) * 1000 / 20
    print(f"sess.run baseline: {base_ms:.3f} ms/step")

    for dev_type in ("dml", "gpu", "cuda"):
        try:
            io = sess.io_binding()
            ort_vals = {
                k: ort.OrtValue.ortvalue_from_numpy(v, dev_type, 0) for k, v in feed.items()
            }
            for k, ov in ort_vals.items():
                io.bind_ortvalue_input(k, ov)
            out_ov = ort.OrtValue.ortvalue_from_numpy(np.zeros((2, 80, 242), dtype=np.float32), dev_type, 0)
            io.bind_ortvalue_output("v_pred", out_ov)
            io.synchronize_inputs()
            sess.run_with_iobinding(io)
            io.synchronize_outputs()
            out = out_ov.numpy()
            t0 = time.perf_counter()
            for _ in range(20):
                io.synchronize_inputs()
                sess.run_with_iobinding(io)
                io.synchronize_outputs()
            iob_ms = (time.perf_counter() - t0) * 1000 / 20
            ref = sess.run(None, feed)[0]
            cos = float(np.dot(out.ravel(), ref.ravel()) / (np.linalg.norm(out) * np.linalg.norm(ref)))
            print(f"IoBinding [{dev_type}]: OK {iob_ms:.3f} ms/step, cos={cos:.6f}")
        except BaseException as e:
            msg = f"{type(e).__name__}: {e}".encode("gbk", errors="replace").decode("gbk", errors="replace")
            print(f"IoBinding [{dev_type}]: FAILED -> {msg[:200]}")


if __name__ == "__main__":
    main()
