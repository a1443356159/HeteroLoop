"""Apply to a tiny in-repository fixture; compile against actual read-only fork headers."""
import argparse
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--reference", type=pathlib.Path, required=True)
parser.add_argument("--compiler", default="g++")
args = parser.parse_args()
reference = args.reference.resolve()
patch = root / "patches/llama_cpp_heteroloop.patch"
subprocess.run(["git", "-C", str(reference), "apply", "--check", str(patch)], check=True)
(root / "build").mkdir(exist_ok=True)
files = re.findall(r"^--- a/(.+)$", patch.read_text(encoding="utf-8"), re.MULTILINE)
hashes = {p: hashlib.sha256((reference / p).read_bytes()).hexdigest() for p in files}
with tempfile.TemporaryDirectory(prefix="bridge-check-", dir=root / "build") as name:
    fixture = pathlib.Path(name)
    for p in files:
        target = fixture / p
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reference / p, target)
    subprocess.run(["git", "init", "-q", str(fixture)], check=True)
    subprocess.run(["git", "-C", str(fixture), "apply", str(patch)], check=True)
    includes = [fixture / "include", fixture / "ggml/include", fixture / "ggml/src/ggml-opencl",
                fixture / "src/models", root / "src", reference / "ggml/src",
                reference / "include", reference / "src", reference / "ggml/include"]
    common = [args.compiler, "-std=c++17", "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-fsyntax-only"]
    for include in includes:
        common += ["-I", str(include)]
    for source in [fixture / "src/llama-heteroloop.cpp", fixture / "src/models/heteroloop-ouro.cpp",
                   root / "src/backends/llama_cpp/device_backend.cpp",
                   root / "src/platform/sm8850/device_factory.cpp",
                   root / "src/platform/cuda/device_factory.cpp",
                   root / "src/platform/sm8850/dmabuf_heap_transport.cpp",
                   root / "src/platform/sm8850/asymmetric_transfer_driver.cpp",
                   root / "src/platform/android/probes.cpp", root / "src/runtime/cli_config.cpp",
                   root / "tools/heteroloop_android_cli.cpp", root / "tests/compile_opencl_contract.cpp"]:
        subprocess.run(common + ["-DHETEROLOOP_LLAMA=1", "-DHETEROLOOP_SM8850_BACKENDS=1", "-DHETEROLOOP_CUDA_BACKEND=1", str(source)], check=True)
    subprocess.run(common + ["-DHETEROLOOP_LLAMA=1", "-DHETEROLOOP_CUDA_CLI=1", str(root / "tools/heteroloop_android_cli.cpp")], check=True)
    # Compile Android-only syscall branches without running them. On Windows,
    # explicit declaration fixtures are used; this is not an NDK ABI/link test.
    android_common = common + ["-D__ANDROID__=1", "-DHETEROLOOP_LLAMA=1"]
    if __import__("os").name == "nt":
        android_common += ["-I", str(root / "tests/android_api_fixture"),
                           "-include", str(root / "tests/android_api_fixture/flags.h")]
    for source in [root / "src/platform/sm8850/dmabuf_heap_transport.cpp",
                   root / "src/platform/android/probes.cpp"]:
        subprocess.run(android_common + [str(source)], check=True)
    # Check source/patch consistency rather than accepting a hand-edited divergent bridge.
    for name, target in [("llama-heteroloop.h", "include/llama-heteroloop.h"),
                         ("llama-heteroloop.cpp", "src/llama-heteroloop.cpp"),
                         ("heteroloop-ouro.cpp", "src/models/heteroloop-ouro.cpp"),
                         ("heteroloop-opencl.inc", "ggml/src/ggml-opencl/heteroloop-opencl.inc")]:
        assert (root / "patches/bridge" / name).read_text(encoding="utf-8") == (fixture / target).read_text(encoding="utf-8")
result = {"status": "PASS", "mode": "host compile-only; no model/device execution",
          "warning_flags": ["-Wall", "-Wextra", "-Wpedantic", "-Werror"],
          "graph_cache_toggle": "compiled cached and transient request paths; execution not validated",
          "translation_units": 12,
          "cuda_path_checks": "CUDA factory and shared CUDA CLI syntax only; no nvcc/link/GPU run",
          "android_syscalls": "2 Android-only branches syntax-checked (Windows uses explicit POSIX declaration fixtures); no NDK ABI/link/run",
          "additional_android_branch_checks": 2,
          "opencl_import": "FP16 KHR extension compiled against API/private-type syntax fixture; NDK/backend link pending",
          "device_factory": "real patched llama/ggml headers; paired loader, planes and bindings syntax-only", "patch_lines": len(patch.read_text(encoding="utf-8").splitlines()),
          "reference_files_sha256": hashes}
(root / "build/llama_bridge_verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
(root / "docs/LLAMA_BRIDGE_VERIFICATION.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print("Patch applies; 12 translation-unit checks (including Android/CUDA factories and both shared CLI branches) compile: PASS")
