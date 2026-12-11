#!/usr/bin/env python3
"""Build/package an identified source archive, only inside the isolated host root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tarfile
import time

ROOT = Path('/home/yuanyiyan/heteroloop_v1_build')
NDK = Path('/home/yuanyiyan/looped-dit-b16-smoke/android-ndk-r27c')
SDK = Path('/home/yuanyiyan/Edge-device-loop-transformer/artifacts/tools/hexagon/6.7.0.0')
MODEL_SHA = '00eecef2dab71d8363fd627bd56dd34d61142eab94f233b45e5a054a2b52ed3a'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--label', required=True)
    args = parser.parse_args()
    if socket.gethostname() != 'flint-1063' or Path.cwd().resolve() != ROOT:
        raise RuntimeError('Wrong host/root')
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,50}', args.label) or not re.fullmatch(r'[0-9a-f]{40}', args.commit):
        raise ValueError('Invalid build identity')
    archive = Path(args.archive).resolve()
    if not archive.is_relative_to(ROOT) or digest(archive) != args.sha256:
        raise ValueError('Archive path/hash mismatch')
    output = ROOT/'results'/args.label
    if output.exists():
        raise FileExistsError('Never overwrite build evidence')
    with (ROOT/'source-build.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output.mkdir(parents=True)
        with tarfile.open(archive) as bundle:
            if bundle.pax_headers.get('comment') != args.commit:
                raise ValueError('git archive commit does not match build identity')
            for entry in bundle:
                if not (ROOT/entry.name).resolve().is_relative_to(ROOT) or not (entry.isfile() or entry.isdir()):
                    raise ValueError('Unsafe archive member')
            bundle.extractall(ROOT)
        # The independent fork already has this repository's structural patch.
        # Refresh canonical bridge files only; never write the reference fork/SDK.
        for name, target in (
            ('llama-heteroloop.h', 'include/llama-heteroloop.h'),
            ('llama-heteroloop.cpp', 'src/llama-heteroloop.cpp'),
            ('heteroloop-ouro.cpp', 'src/models/heteroloop-ouro.cpp'),
            ('heteroloop-opencl.inc', 'ggml/src/ggml-opencl/heteroloop-opencl.inc'),
        ):
            shutil.copyfile(ROOT/'patches/bridge'/name, ROOT/'third_party/llama.cpp'/target)
        env = os.environ.copy()
        env.update(ANDROID_NDK_ROOT=str(NDK), HEXAGON_SDK_ROOT=str(SDK),
                   HEXAGON_TOOLS_ROOT=str(SDK/'tools/HEXAGON_Tools/21.0.04'),
                   LD_LIBRARY_PATH=str(ROOT/'host-deps/usr/lib/x86_64-linux-gnu'),
                   PATH=str(ROOT/'build-tools/bin')+':'+env['PATH'],
                   TMPDIR=str(ROOT/'tmp'), PYTHONDONTWRITEBYTECODE='1')
        build = ROOT/'build/android-sm8850'
        cmake = str(ROOT/'build-tools/cmake/data/bin/cmake')
        commands = [
            [cmake, '-S', str(ROOT), '-B', str(build), '-G', 'Ninja',
             '-DCMAKE_TOOLCHAIN_FILE='+str(ROOT/'cmake/android_sm8850.cmake'),
             '-DCMAKE_MAKE_PROGRAM='+str(ROOT/'build-tools/bin/ninja'),
             '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_TESTING=OFF', '-DHETEROLOOP_LLAMA=ON',
             '-DLLAMA_CPP_DIR='+str(ROOT/'third_party/llama.cpp'),
             '-DOpenCL_INCLUDE_DIR=/home/yuanyiyan/ouro-resident-wfd-20261204/OpenCL-Headers',
             '-DOpenCL_LIBRARY=/data/A40/edge-loop-staged/yuanyiyan/backend-matrix.GE0P3lKa/libOpenCL.so'],
            [cmake, '--build', str(build), '--parallel', '6', '--target',
             'heteroloop', 'heteroloop_replay', 'heteroloop_android_cli', 'htp-v81'],
        ]
        started = time.monotonic()
        record = dict(source_commit=args.commit, archive_sha256=args.sha256, commands=commands, status='building')
        try:
            for i, command in enumerate(commands):
                print('BUILD_PHASE', i, flush=True)
                with (output/('configure.log' if i == 0 else 'build.log')).open('w') as log:
                    subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            package = ROOT/'package'

            def copy(source, target):
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)

            for name in ('heteroloop_android_cli', 'heteroloop_replay'):
                copy(build/name, package/name)
            for source in sorted((build/'bin').glob('lib*.so')):
                copy(source, package/'lib'/source.name)
            copy(build/'llama/ggml/src/ggml-hexagon/libggml-htp-v81.so', package/'lib/libggml-htp-v81.so')
            copy(NDK/'toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so', package/'lib/libc++_shared.so')
            for directory, pattern in (('configs', '*.json'), ('profiles', '*.json'), ('prompts', '*.txt')):
                for source in sorted((ROOT/directory).glob(pattern)):
                    copy(source, package/directory/source.name)
            for source in sorted((ROOT/'prompts').glob('*.jsonl')):
                copy(source, package/'prompts'/source.name)
            for source in sorted((ROOT/'experiments/token_exit').glob('*.json')):
                copy(source, package/'experiments/token_exit'/source.name)
            if digest(package/'ouro-q4.gguf') != MODEL_SHA:
                raise ValueError('Staged GGUF hash mismatch')
            record.update(status='pass', package_sha256={str(p.relative_to(package)): digest(p)
                for p in sorted(package.rglob('*')) if p.is_file() and p.name != 'demo_build.json'})
            (package/'demo_build.json').write_text(json.dumps(record, indent=2))
        except BaseException as error:
            record.update(status='failed', error=str(error))
            raise
        finally:
            record['elapsed_seconds'] = time.monotonic()-started
            (output/'build.json').write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
