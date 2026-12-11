#!/usr/bin/env python3
"""Reproducible CUDA build in the authorized isolated flint-1058 workspace."""
import argparse
import fcntl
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

ROOT=Path('/home/yuanyiyan/heteroloop_cuda_accuracy')
GPU='GPU-5230ed6b-99d1-5f7f-b746-707c95ab50ce'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def extract(archive,sha,commit=None):
    if not archive.resolve().is_relative_to(ROOT) or digest(archive)!=sha:raise ValueError('Source archive path/hash')
    with tarfile.open(archive) as bundle:
        if commit is not None and bundle.pax_headers.get('comment')!=commit:raise ValueError('git archive commit mismatch')
        for member in bundle:
            if not (ROOT/member.name).resolve().is_relative_to(ROOT) or not (member.isfile() or member.isdir()):raise ValueError('Unsafe source member')
        bundle.extractall(ROOT)

def main():
    p=argparse.ArgumentParser()
    for name in ('archive','sha256','commit','llama-archive','llama-sha256','label'):p.add_argument('--'+name,required=True)
    args=p.parse_args()
    if socket.gethostname()!='flint-1058' or Path.cwd().resolve()!=ROOT:raise RuntimeError('Wrong host/root')
    if not re.fullmatch('[0-9a-f]{40}',args.commit) or not re.fullmatch('[a-z0-9][a-z0-9_-]{0,50}',args.label):raise ValueError('Build identity')
    output=ROOT/'results'/args.label
    if output.exists():raise FileExistsError('Never overwrite build evidence')
    with (ROOT/'source-build.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);output.mkdir()
        extract(Path(args.archive),args.sha256,args.commit)
        extract(Path(args.llama_archive),args.llama_sha256)
        for required in ('src/models/llama.cpp','src/models/arloop.cpp','src/models/heteroloop-ouro.cpp'):
            if not (ROOT/'third_party/llama.cpp'/required).is_file():raise RuntimeError('Incomplete llama source archive: '+required)
        # Older isolated source archives already contain the bridge patch, but
        # not its standalone-example guard. Apply just this root CMake hunk.
        standalone=ROOT/'third_party/llama.cpp/CMakeLists.txt'
        guard='if (LLAMA_BUILD_EXAMPLES)\n    add_subdirectory(examples/arloop-smoke)\nendif()'
        if guard not in standalone.read_text():
            patch=str(ROOT/'patches/llama_cpp_heteroloop.patch')
            subprocess.run(['git','apply','--check','--include=CMakeLists.txt',patch],cwd=standalone.parent,check=True)
            subprocess.run(['git','apply','--include=CMakeLists.txt',patch],cwd=standalone.parent,check=True)
        for name,destination in [('llama-heteroloop.h','include/llama-heteroloop.h'),('llama-heteroloop.cpp','src/llama-heteroloop.cpp'),
                                 ('heteroloop-ouro.cpp','src/models/heteroloop-ouro.cpp'),('heteroloop-opencl.inc','ggml/src/ggml-opencl/heteroloop-opencl.inc')]:
            shutil.copyfile(ROOT/'patches/bridge'/name,ROOT/'third_party/llama.cpp'/destination)
        prefix=ROOT/'toolchain/env';build=ROOT/'build/cuda-accuracy'
        (ROOT/'cache/cuda').mkdir(parents=True,exist_ok=True)
        env=os.environ.copy();env.update(PATH=str(prefix/'bin')+':'+env['PATH'],TMPDIR=str(ROOT/'tmp'),
            XDG_CACHE_HOME=str(ROOT/'cache'),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES=GPU,
            CUDA_CACHE_PATH=str(ROOT/'cache/cuda'),
            LD_LIBRARY_PATH=':'.join(map(str,[build/'bin',prefix/'lib',prefix/'targets/x86_64-linux/lib'])),
            CUDAToolkit_ROOT=str(prefix),LLAMA_CPP_DIR=str(ROOT/'third_party/llama.cpp'))
        cmake=str(prefix/'bin/cmake');cxx=str(prefix/'bin/x86_64-conda-linux-gnu-c++')
        if not Path(cxx).exists():cxx=str(prefix/'bin/x86_64-conda-linux-gnu-g++')
        commands=[
            [cmake,'--preset','cuda-accuracy','-DCMAKE_C_COMPILER='+str(prefix/'bin/x86_64-conda-linux-gnu-cc'),
             '-DCMAKE_CXX_COMPILER='+cxx,'-DCMAKE_CUDA_COMPILER='+str(prefix/'bin/nvcc'),
             '-DCMAKE_CUDA_HOST_COMPILER='+cxx,'-DCUDAToolkit_ROOT='+str(prefix),
             '-DCUDAToolkit_TARGET_DIR='+str(prefix/'targets/x86_64-linux'),
             '-DCMAKE_PREFIX_PATH='+str(prefix/'targets/x86_64-linux')+';'+str(prefix),
             '-DCMAKE_MAKE_PROGRAM='+str(prefix/'bin/ninja')],
            [cmake,'--build',str(build),'--parallel','6'],
            [str(prefix/'bin/ctest'),'--test-dir',str(build),'--output-on-failure','--parallel','4']]
        record={'source_commit':args.commit,'source_archive_sha256':args.sha256,'llama_archive_sha256':args.llama_sha256,
                'builder_sha256':digest(Path(__file__)),
                'commands':commands,'status':'building'}
        started=time.monotonic()
        try:
            for name,command in zip(('configure','build','ctest'),commands):
                print('CUDA_BUILD_PHASE',name,flush=True)
                with (output/(name+'.log')).open('w') as log:subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            record.update(status='pass',binary_sha256=digest(build/'heteroloop_cuda_cli'))
        except BaseException as error:
            record.update(status='failed',error=str(error));raise
        finally:
            record['elapsed_seconds']=time.monotonic()-started
            (output/'build.json').write_text(json.dumps(record,indent=2))
        print(json.dumps(record),flush=True)

if __name__=='__main__':main()
