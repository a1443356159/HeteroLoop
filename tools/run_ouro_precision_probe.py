#!/usr/bin/env python3
"""Paired Ouro weight-path controls. Run only in the isolated CUDA checkout."""
import argparse
from contextlib import ExitStack
import ctypes as C
import fcntl
import json
import math
import mmap
import os
from pathlib import Path
import re
import signal
import socket
import struct
import subprocess
import time

import run_cuda_accuracy_suite as suite

ROOT = suite.ROOT
CHECKPOINT = Path('/home/yuanyiyan/loop-kv-cross-model-20261127/models/ouro/model.safetensors')
SOURCE_SHA = '58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af'
TEMPLATE = ROOT / 'models/ouro-q4.gguf'
BIN = ROOT / 'build/cuda-accuracy/heteroloop_cuda_cli'
F32, Q4_0, Q6_K, BF16 = 0, 2, 14, 30


def source_key(name):
    top = {'output': 'lm_head', 'output_norm': 'model.norm', 'token_embd': 'model.embed_tokens'}
    layers = {
        'attn_k': 'self_attn.k_proj', 'attn_q': 'self_attn.q_proj',
        'attn_v': 'self_attn.v_proj', 'attn_output': 'self_attn.o_proj',
        'attn_norm': 'input_layernorm', 'post_attention_norm': 'input_layernorm_2',
        'ffn_norm': 'post_attention_layernorm', 'post_ffw_norm': 'post_attention_layernorm_2',
        'ffn_down': 'mlp.down_proj', 'ffn_up': 'mlp.up_proj', 'ffn_gate': 'mlp.gate_proj',
    }
    parts = name.removesuffix('.weight').split('.')
    if len(parts) == 1:
        return top[parts[0]] + '.weight'
    return f'model.layers.{parts[1]}.{layers[parts[2]]}.weight'


def bf16_header(stream):
    """Only for the pinned GGUF v3. Preserve vocabulary, RoPE and all other model metadata."""
    def integer(size=4):
        return int.from_bytes(stream.read(size), 'little')

    def string():
        return stream.read(integer(8)).decode()

    def skip(kind):
        if kind == 8:
            stream.seek(integer(8), 1)
        elif kind == 9:
            element = integer()
            for _ in range(integer(8)):
                skip(element)
        else:
            stream.seek([1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][kind], 1)

    if stream.read(8) != b'GGUF\x03\0\0\0':
        raise ValueError('Expected GGUF v3')
    count, fields = integer(8), integer(8)
    tag = None
    for _ in range(fields):
        key, kind = string(), integer()
        if key == 'general.file_type':
            tag = stream.tell()
            if kind != 4 or integer() != 2:
                raise ValueError('Expected mostly Q4_0')
        elif key == 'general.alignment':
            if kind != 4 or integer() != 32:
                raise ValueError('Unexpected alignment')
        else:
            skip(kind)
    end = stream.tell()
    stream.seek(0)
    header = bytearray(stream.read(end))
    struct.pack_into('<I', header, tag, 32)  # LLAMA_FTYPE_MOSTLY_BF16
    records = []
    offset = 0
    for _ in range(count):
        name = string()
        shape = tuple(integer(8) for _ in range(integer()))
        kind, old_offset = integer(), integer(8)
        records.append((name, shape, kind, old_offset))
        key = name.encode()
        header.extend(struct.pack('<Q', len(key)) + key + struct.pack('<I', len(shape)))
        header.extend(struct.pack('<' + 'Q' * len(shape), *shape))
        header.extend(struct.pack('<IQ', F32 if kind == F32 else BF16, offset))
        offset += math.prod(shape) * (4 if kind == F32 else 2)
        if offset % 32 or kind not in (F32, Q4_0, Q6_K):
            raise ValueError('Unexpected tensor layout')
    header.extend(bytes(-len(header) % 32))
    return header, records


def anonymous_file(stack, name):
    fd = os.memfd_create(name, os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
    return stack.enter_context(os.fdopen(fd, 'w+b'))


def prepare(stack):
    """Generate both models from a single BF16 source. Never modify the deployment file."""
    lib = C.CDLL(str(BIN.parent / 'bin/libggml-base.so'))
    lib.ggml_bf16_to_fp32_row.argtypes = [C.c_void_p, C.c_void_p, C.c_int64]
    lib.ggml_bf16_to_fp32_row.restype = None
    lib.ggml_quantize_chunk.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_int64,
                                        C.c_int64, C.c_int64, C.c_void_p]
    lib.ggml_quantize_chunk.restype = C.c_size_t
    models = {key: anonymous_file(stack, key) for key in ('bf16', 'q4')}
    different = []
    with CHECKPOINT.open('rb') as src, TEMPLATE.open('rb') as gguf:
        table = json.loads(src.read(int.from_bytes(src.read(8), 'little')))
        base = src.tell()
        header, records = bf16_header(gguf)
        models['bf16'].write(header)
        gguf.seek(0)
        models['q4'].write(gguf.read(len(header)))
        unused = set(table) - {source_key(r[0]) for r in records} - {'__metadata__'}
        if unused != {'model.early_exit_gate.weight', 'model.early_exit_gate.bias'}:
            raise ValueError('Unexpected checkpoint coverage')
        with mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_COPY) as weights:
            for name, shape, kind, offset in records:
                entry = table[source_key(name)]
                start, end = entry['data_offsets']
                n = math.prod(shape)
                if (entry['dtype'] != 'BF16' or entry['shape'] != list(reversed(shape))
                        or end - start != 2*n or base + end > len(weights)):
                    raise ValueError(name)
                values = C.create_string_buffer(4*n)
                addr = C.addressof(C.c_char.from_buffer(weights, base + start))
                lib.ggml_bf16_to_fp32_row(addr, values, n)
                if kind == F32:
                    models['bf16'].write(values)
                    payload = values
                else:
                    models['bf16'].write(memoryview(weights)[base + start:base + end])
                    block, size = (32, 18) if kind == Q4_0 else (256, 210)
                    if len(shape) != 2 or shape[0] % block:
                        raise ValueError(name)
                    payload = C.create_string_buffer(n // block * size)
                    written = lib.ggml_quantize_chunk(kind, values, payload, 0, shape[1], shape[0], None)
                    if written != len(payload):
                        raise ValueError('Quantization size mismatch')
                models['q4'].seek(len(header) + offset)
                models['q4'].write(payload)
                gguf.seek(len(header) + offset)
                if gguf.read(len(payload)) != payload.raw:
                    different.append(name)
                del values, payload
    hashes = {}
    for name, file in models.items():
        file.flush()
        fcntl.fcntl(file, fcntl.F_ADD_SEALS, fcntl.F_SEAL_SEAL | fcntl.F_SEAL_WRITE |
                    fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK)
        hashes[name] = suite.digest(Path(f'/proc/self/fd/{file.fileno()}'))
    return models, dict(sha256=hashes, unused=sorted(unused), tensor_count=len(records),
                        repacked_vs_deployed_different_tensors=different)


def cases(dataset):
    fixed = ['--config', 'configs/cuda_accuracy_r2_async.json']
    adaptive = ['--config', 'configs/token_adaptive.json', '--token-exit-config',
                'experiments/token_exit/experimental_logits.json']
    for depth in (2, 3):
        yield f'r{depth}', dataset, fixed + ['--fixed-output-depth', str(depth)]
    yield 'adaptive', dataset, adaptive
    yield 'repair', dataset, fixed + ['--accuracy-kind', 'repaired_prefix', '--tool-window-ms', '0']
    yield 'stale', 'prompts/kv_invalidation.jsonl', fixed + ['--accuracy-kind', 'kv_invalidation']


def run_case(run, model, dataset, flags, env):
    for _ in range(60):
        state = suite.gpu_state()
        if state['used_mib'] <= 64 and state['utilization'] == 0 and state['temperature_c'] <= 55:
            break
        time.sleep(2)
    else:
        raise RuntimeError('GPU busy or hot')
    run.mkdir()
    count = len(Path(dataset).read_text().splitlines())
    cmd = [str(BIN), '--model', f'/proc/self/fd/{model.fileno()}', '--capacity', '512',
           '--mode', 'accuracy', '--experiment', 'custom', '--prompt-file', 'prompts/smoke.txt',
           '--dataset-file', str(dataset), '--max-examples', str(count), '--output', str(run/'events.jsonl'),
           '--timing-policy', 'on_demand', *flags]
    record = dict(command=cmd, gpu_start=state, peak_c=state['temperature_c'])
    print('CUDA_RUN', run.name, flush=True)
    started = time.monotonic()
    with (run/'console.log').open('w') as log, (run/'gpu.jsonl').open('w') as monitor:
        proc = subprocess.Popen(cmd, env=env, pass_fds=(model.fileno(),), stdout=log, stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                time.sleep(2)
                sample = suite.gpu_state()
                print(json.dumps(sample), file=monitor, flush=True)
                record['peak_c'] = max(record['peak_c'], sample['temperature_c'])
                if sample['temperature_c'] > 75 or time.monotonic() - started > 1800:
                    raise RuntimeError('Temperature or wall-time limit')
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=15)
            record.update(returncode=proc.returncode, wall_seconds=time.monotonic() - started)
            (run/'exit.json').write_text(json.dumps(record, indent=2))
    if proc.returncode:
        raise RuntimeError(f'{run.name} failed')
    rows = [json.loads(line) for line in (run/'events.jsonl').read_text().splitlines()]
    suite.verify_events(rows, 'accuracy')
    return suite.digest(run/'events.jsonl')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', required=True)
    parser.add_argument('--build-label', required=True)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--dataset', type=Path, default=Path('prompts/precision_probe.jsonl'))
    args = parser.parse_args()
    if socket.gethostname() != 'flint-1058' or Path.cwd().resolve() != ROOT:
        raise RuntimeError('Unexpected CUDA host')
    if not all(re.fullmatch('[a-z0-9][a-z0-9_-]{0,50}', s) for s in (args.label, args.build_label)):
        raise ValueError('Invalid identity')
    if not re.fullmatch('GPU-[0-9a-fA-F-]{36}', args.gpu_uuid) or not args.dataset.resolve().is_relative_to(ROOT):
        raise ValueError('Unexpected GPU or dataset')
    suite.GPU = args.gpu_uuid
    out = ROOT / 'results' / args.label
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    with ExitStack() as stack:
        source = stack.enter_context((ROOT/'source-build.lock').open('a+'))
        fcntl.flock(source, fcntl.LOCK_SH | fcntl.LOCK_NB)
        build = json.loads((ROOT/'results'/args.build_label/'build.json').read_text())
        if (build['status'] != 'pass' or suite.digest(BIN) != build['binary_sha256']
                or suite.digest(TEMPLATE) != suite.MODEL_SHA or suite.digest(CHECKPOINT) != SOURCE_SHA):
            raise RuntimeError('Build or checkpoint mismatch')
        out.mkdir()
        models, info = prepare(stack)
        inputs = [args.dataset, Path(__file__), Path(suite.__file__), Path('prompts/kv_invalidation.jsonl'),
                  Path('configs/cuda_accuracy_r2_async.json'), Path('configs/token_adaptive.json'),
                  Path('experiments/token_exit/experimental_logits.json'), *sorted((BIN.parent/'bin').glob('lib*.so'))]
        info.update(source_commit=build['source_commit'], binary_sha256=build['binary_sha256'],
                    checkpoint_sha256=SOURCE_SHA, deployed_sha256=suite.MODEL_SHA, gpu=suite.GPU,
                    inputs={p.name: suite.digest(p) for p in inputs}, events={}, status='running')
        (out/'manifest.json').write_text(json.dumps(info, indent=2))
        print('Repacked tensors different from deployed:', len(info['repacked_vs_deployed_different_tensors']))
        prefix = ROOT/'toolchain/env'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=suite.GPU, TMPDIR=str(ROOT/'tmp'),
                   XDG_CACHE_HOME=str(ROOT/'cache'), CUDA_CACHE_PATH=str(ROOT/'cache/cuda'),
                   LD_LIBRARY_PATH=':'.join(map(str, [BIN.parent/'bin', prefix/'lib', prefix/'targets/x86_64-linux/lib'])))
        if info['sha256']['q4'] != suite.MODEL_SHA:
            models['deployed'] = stack.enter_context(TEMPLATE.open('rb'))
        lock = stack.enter_context((ROOT/f'device-{suite.GPU}.lock').open('a+'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.write(json.dumps(dict(pid=os.getpid(), label=args.label)))
        lock.flush()
        try:
            for key, model in models.items():
                for name, dataset, flags in cases(args.dataset):
                    run = out / f'{key}-{name}'
                    info['events'][run.name] = run_case(run, model, dataset, flags, env)
                    (out/'manifest.json').write_text(json.dumps(info, indent=2))
            info.update(status='pass', gpu_end=suite.gpu_state())
            (out/'manifest.json').write_text(json.dumps(info, indent=2))
        finally:
            lock.truncate(0)
            lock.flush()


if __name__ == '__main__':
    main()
