import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODELS = ROOT / "models"
REMOTE_MODELS = Path(r"G:\我的云端硬盘\seed_vc_onnx_delivery\models")
REPORT = Path(__file__).parent / "artifact_report.json"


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
    expected = json.loads(REPORT.read_text(encoding="utf-8"))
    total, ok = 0, 0
    t0 = time.perf_counter()
    for prof, data in expected.items():
        remote_manifest = (REMOTE_MODELS / prof / "manifest.json").read_bytes()
        local_manifest_path = LOCAL_MODELS / prof / "manifest.json"
        if not local_manifest_path.exists() or local_manifest_path.read_bytes() != remote_manifest:
            print(f"[MANIFEST_MISMATCH] {prof}/manifest.json")
        manifest = json.loads(remote_manifest.decode("utf-8"))
        for key, entry in data["manifest_models"].items():
            total += 1
            expected_sha = manifest["models"][key]["sha256"]
            p = LOCAL_MODELS / prof / entry["file"]
            if not p.exists():
                print(f"[MISSING] {p.relative_to(ROOT)}")
                continue
            if p.stat().st_size != entry["size_bytes"]:
                print(f"[SIZE_MISMATCH] {p.relative_to(ROOT)}")
                continue
            if sha256_of(p) == expected_sha:
                ok += 1
            else:
                print(f"[SHA256_MISMATCH] {p.relative_to(ROOT)}")
    onnx_count = len(list(LOCAL_MODELS.glob("*/*.onnx")))
    manifest_count = len(list(LOCAL_MODELS.glob("*/manifest.json")))
    print(f"Local models check: manifest_sha256={ok}/{total} OK, onnx_files={onnx_count}, manifests={manifest_count}, elapsed={time.perf_counter()-t0:.1f}s")
    if ok != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
