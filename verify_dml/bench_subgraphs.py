import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort

DELIVERY = Path(r"G:\我的云端硬盘\seed_vc_onnx_delivery")
MODELS = DELIVERY / "models"


def make_feed(sess: ort.InferenceSession, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    feed = {}
    for inp in sess.get_inputs():
        shape = [
            d if isinstance(d, int) and d > 0 else (998 if inp.name == "fbank" else 128)
            for d in inp.shape
        ]
        name = inp.name.lower()
        if inp.type in ("tensor(int64)", "tensor(int32)"):
            dtype = np.int64 if inp.type == "tensor(int64)" else np.int32
            if "pos" in name:
                total = int(np.prod(shape))
                arr = (np.arange(total) % 512).reshape(shape).astype(dtype)
            elif "cond_tokens" in name or "narrow" in name:
                arr = rng.integers(0, 32, size=shape, dtype=dtype)
            else:
                arr = rng.integers(0, 2048, size=shape, dtype=dtype)
        elif inp.type == "tensor(float16)":
            if "wav" in name:
                arr = rng.uniform(-0.5, 0.5, size=shape).astype(np.float16)
            else:
                arr = (rng.standard_normal(shape) * 0.5).astype(np.float16)
        elif inp.type == "tensor(bool)":
            arr = np.ones(shape, dtype=bool)
        else:
            if "wav" in name:
                arr = rng.uniform(-0.5, 0.5, size=shape).astype(np.float32)
            elif name == "t":
                arr = np.full(shape, 0.5, dtype=np.float32)
            else:
                arr = (rng.standard_normal(shape) * 0.5).astype(np.float32)
        feed[inp.name] = arr
    return feed


def create_session(path: Path, ep: str, device_id: int = 0):
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    if ep == "dml":
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.enable_mem_pattern = False
        providers = [("DmlExecutionProvider", {"device_id": str(device_id)}), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
    load_s = time.perf_counter() - t0
    return sess, load_s


def ep_assignment(sess: ort.InferenceSession):
    counts = Counter()
    cpu_ops = Counter()
    for sub in sess._sess.get_provider_graph_assignment_info():
        nodes = sub.get_nodes()
        counts[sub.ep_name] += len(nodes)
        if sub.ep_name != "DmlExecutionProvider":
            for n in nodes:
                cpu_ops[n.op_type] += 1
    return dict(counts), dict(cpu_ops)


def bench_session(sess: ort.InferenceSession, feed: dict, iters: int):
    outs = sess.run(None, feed)
    sess.run(None, feed)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        outs = sess.run(None, feed)
        times.append((time.perf_counter() - t0) * 1000.0)
    has_nan = any(
        np.isnan(o).any() or np.isinf(o).any()
        for o in outs
        if np.issubdtype(o.dtype, np.floating)
    )
    return outs, float(np.median(times)), float(np.mean(times)), has_nan


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles", nargs="+", default=["realtime_v1", "offline_v2", "offline_v1_whisper", "offline_v1_svc"])
    parser.add_argument("--intel", action="store_true", help="Also test on Intel Arc (device_id=1)")
    parser.add_argument("--models", nargs="+", default=None, help="Only run specific model keys")
    parser.add_argument("--out", type=str, default=str(Path(__file__).parent / "subgraph_bench.json"))
    args = parser.parse_args()

    results = {}
    for prof in args.profiles:
        pdir = MODELS / prof
        manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
        print(f"\n================ {prof} ================", flush=True)
        prof_res = {}
        for key, entry in manifest["models"].items():
            if entry is None:
                continue
            if args.models and key not in args.models:
                continue
            fname = entry["file"]
            fpath = pdir / fname
            if not fpath.exists():
                print(f"  [MISSING] {fname}", flush=True)
                continue

            t0 = time.perf_counter()
            sess_cpu, load_cpu = create_session(fpath, "cpu")
            feed = make_feed(sess_cpu)
            iters = 3 if fpath.stat().st_size > 150 * 1024 * 1024 else 8
            if fpath.stat().st_size > 200 * 1024 * 1024 and key == "vocoder":
                outs_cpu = sess_cpu.run(None, feed)
                med_cpu, nan_cpu = float("nan"), False
            else:
                outs_cpu, med_cpu, _, nan_cpu = bench_session(sess_cpu, feed, iters)
            del sess_cpu
            t_cpu_done = time.perf_counter() - t0

            rec = {
                "file": fname,
                "size_mb": round(fpath.stat().st_size / 1048576, 2),
                "cpu": {"load_s": round(load_cpu, 3), "median_ms": round(med_cpu, 3), "nan": nan_cpu},
                "dml": {},
            }
            print(f"  {key:16s} {fname:32s} CPU: {med_cpu:8.2f} ms (load {load_cpu:.2f}s, nan={nan_cpu})", flush=True)

            devices = [("rtx4060", 0)] + ([("intel_arc", 1)] if args.intel else [])
            for dev_name, dev_id in devices:
                try:
                    sess_dml, load_dml = create_session(fpath, "dml", dev_id)
                    assign, cpu_ops = ep_assignment(sess_dml)
                    outs_dml, med_dml, _, nan_dml = bench_session(sess_dml, feed, iters)
                    sims = [cos_sim(a, b) for a, b in zip(outs_cpu, outs_dml) if np.issubdtype(a.dtype, np.floating)]
                    errs = [float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) for a, b in zip(outs_cpu, outs_dml) if np.issubdtype(a.dtype, np.floating)]
                    int_matches = [
                        float(np.mean(a == b))
                        for a, b in zip(outs_cpu, outs_dml)
                        if np.issubdtype(a.dtype, np.integer)
                    ]
                    min_cos = min(sims) if sims else None
                    max_err = max(errs) if errs else None
                    min_tok = min(int_matches) if int_matches else None
                    speedup = med_cpu / med_dml if med_dml > 0 and med_cpu == med_cpu else 0
                    rec["dml"][dev_name] = {
                        "load_s": round(load_dml, 3),
                        "median_ms": round(med_dml, 3),
                        "speedup_vs_cpu": round(speedup, 2),
                        "nan": nan_dml,
                        "min_cos_vs_cpu": round(min_cos, 6) if min_cos is not None else None,
                        "max_abs_err_vs_cpu": max_err,
                        "min_token_match_vs_cpu": round(min_tok, 6) if min_tok is not None else None,
                        "ep_nodes": assign,
                        "cpu_fallback_ops": cpu_ops,
                    }
                    fb_str = f" CPU_FALLBACK={cpu_ops}" if cpu_ops else ""
                    metric_str = (
                        f"cos={min_cos:.6f} max_err={max_err:.3e}"
                        if min_cos is not None
                        else f"token_match={min_tok:.6f}"
                    )
                    print(
                        f"     DML[{dev_name:8s}]: {med_dml:8.2f} ms ({speedup:5.2f}x vs CPU) | "
                        f"load={load_dml:5.2f}s | {metric_str} nan={nan_dml} | "
                        f"nodes={assign}{fb_str}",
                        flush=True,
                    )
                    del sess_dml
                except BaseException as e:
                    msg = f"{type(e).__name__}: {e}".encode("gbk", errors="replace").decode("gbk", errors="replace")
                    rec["dml"][dev_name] = {"error": msg}
                    print(f"     DML[{dev_name:8s}]: FAILED -> {msg}", flush=True)
            prof_res[key] = rec
            print(f"     (cpu wall {t_cpu_done:.1f}s)", flush=True)
        results[prof] = prof_res
        Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
