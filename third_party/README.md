# External dependencies

The default host build has no third-party source dependency. No llama.cpp checkout or model is vendored.

For deployment, place a separate writable llama.cpp fork at `third_party/llama.cpp` (ignored by Git), or set `LLAMA_CPP_DIR` to another explicitly writable checkout. Apply `patches/llama_cpp_heteroloop.patch` there. The patch is based on the local `loop-ar-edge/third_party/llama.cpp` source layout; `tools/verify_llama_bridge.py` records SHA-256 identities of all touched reference files. The reference snapshot has no `.git`, so an unverified upstream revision is not presented as its exact source identity. The Edge engine registration script names base revision `17701e48d7fa3b7dac949cb9e5e6d241a382333c`; local modifications are identified by file hashes.

The patch contains a minimal `edge_ouro` loader. GGUF metadata must describe physical_layers=24, loop_count=4, block_count=96, embedding=2048, heads=16, KV heads=16, head_dim=128, FFN=5632. K/V storage is FP16 and untransposed. Native `arloop.cpp` describes another architecture and cannot load this model correctly.

No scripts clone dependencies or apply changes to the read-only engineering references. Supply the target OpenCL development files, NDK and Hexagon SDK locally for an Android build.
