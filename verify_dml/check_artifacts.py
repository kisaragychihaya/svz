import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import onnx

DELIVERY = Path(r"G:\我的云端硬盘\seed_vc_onnx_delivery")
MODELS = DELIVERY / "models"
OUT_JSON = Path(__file__).parent / "artifact_report.json"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main():
    report = {}
    for profile_dir in sorted(MODELS.iterdir()):
        if not profile_dir.is_dir():
            continue
        manifest_path = profile_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"\n=== {profile_dir.name} (sr={manifest['sample_rate']}) ===", flush=True)
        prof_entry = {"manifest_models": {}, "onnx_files": {}}
        for key, entry in manifest["models"].items():
            if entry is None:
                continue
            p = profile_dir / entry["file"]
            t0 = time.perf_counter()
            digest = sha256_of(p)
            dt = time.perf_counter() - t0
            ok = digest == entry["sha256"]
            prof_entry["manifest_models"][key] = {
                "file": entry["file"],
                "sha256_ok": ok,
                "size_bytes": p.stat().st_size,
                "expected_size": entry.get("size_bytes"),
            }
            print(f"  manifest[{key:16s}] {entry['file']:32s} sha256_ok={ok} ({dt:.2f}s)", flush=True)

        import gc

        for onnx_path in sorted(profile_dir.glob("*.onnx")):
            model = None
            for attempt in range(3):
                try:
                    model = onnx.load(str(onnx_path), load_external_data=False)
                    break
                except OSError as e:
                    print(f"  [RETRY {attempt+1}] {onnx_path.name}: {e}", flush=True)
                    time.sleep(2)
            if model is None:
                raise RuntimeError(f"Failed to read {onnx_path}")
            opset = next((op.version for op in model.opset_import if op.domain == ""), None)
            ops = Counter(n.op_type for n in model.graph.node)
            dyn_dims = []
            for inp in model.graph.input:
                for d in inp.type.tensor_type.shape.dim:
                    if d.dim_param:
                        dyn_dims.append(d.dim_param)
            rec = {
                "opset": opset,
                "nodes": len(model.graph.node),
                "shape_ops": ops.get("Shape", 0),
                "range_ops": ops.get("Range", 0),
                "dynamic_dims": dyn_dims,
                "inputs": [
                    {
                        "name": i.name,
                        "dtype": onnx.TensorProto.DataType.Name(i.type.tensor_type.elem_type),
                        "shape": [d.dim_value if d.dim_value else d.dim_param for d in i.type.tensor_type.shape.dim],
                    }
                    for i in model.graph.input
                ],
                "outputs": [
                    {
                        "name": o.name,
                        "dtype": onnx.TensorProto.DataType.Name(o.type.tensor_type.elem_type),
                        "shape": [d.dim_value if d.dim_value else d.dim_param for d in o.type.tensor_type.shape.dim],
                    }
                    for o in model.graph.output
                ],
                "top_ops": ops.most_common(8),
            }
            del model
            gc.collect()
            prof_entry["onnx_files"][onnx_path.name] = rec
            print(
                f"  graph {onnx_path.name:34s} opset={opset} nodes={rec['nodes']:5d} "
                f"Shape={rec['shape_ops']} Range={rec['range_ops']} dyn={dyn_dims}",
                flush=True,
            )
        report[profile_dir.name] = prof_entry
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved report to {OUT_JSON}")


if __name__ == "__main__":
    main()
