#!/usr/bin/env python3
"""Explicit real-GPU checks for the CUDA kernels used in an existing build."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time

from run_cuda_accuracy_suite import ROOT, GPU, digest, gpu_state


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--build-label',required=True)
    parser.add_argument('--label',required=True)
    args=parser.parse_args()
    if socket.gethostname()!='flint-1058' or Path.cwd().resolve()!=ROOT:
        raise RuntimeError('Wrong host/root')
    for label in (args.build_label,args.label):
        if not re.fullmatch('[a-z0-9][a-z0-9_-]{0,50}',label):
            raise ValueError('Invalid label')
    out=ROOT/'results'/args.label
    with (ROOT/'source-build.lock').open('a+') as src:
        fcntl.flock(src,fcntl.LOCK_SH|fcntl.LOCK_NB)
        record=json.loads((ROOT/'results'/args.build_label/'build.json').read_text())
        build=ROOT/'build/cuda-accuracy'
        if record['status']!='pass' or digest(build/'heteroloop_cuda_cli')!=record['binary_sha256']:
            raise RuntimeError('Build mismatch')
        out.mkdir()
        prefix=ROOT/'toolchain/env'
        target=prefix/'targets/x86_64-linux'
        source=ROOT/'tests/check_cuda_decode_ops.cpp'
        archive=build/'libheteroloop_cuda_ops.a'
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,TMPDIR=str(ROOT/'tmp'),XDG_CACHE_HOME=str(ROOT/'cache'),
                 CUDA_CACHE_PATH=str(ROOT/'cache/cuda'),LD_LIBRARY_PATH=f"{prefix}/lib:{target}/lib")
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temp:
            binary=Path(temp)/'check_cuda_decode_ops'
            cmd=[str(prefix/'bin/x86_64-conda-linux-gnu-c++'),'-std=c++17','-O2','-Wall','-Wextra','-Werror',
                 '-Isrc','-I'+str(target/'include'),str(source),str(archive),'-L'+str(target/'lib'),'-lcudart','-o',str(binary)]
            subprocess.run(cmd,check=True,env=env)
            with (ROOT/('device-'+GPU+'.lock')).open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                lock.write(json.dumps({'pid':os.getpid(),'label':args.label}))
                lock.flush()
                try:
                    for _ in range(60):
                        start=gpu_state()
                        if start['temperature_c']<=55 and start['used_mib']<=64 and not start['utilization']:
                            break
                        time.sleep(2)
                    else:
                        raise RuntimeError('GPU is busy or hot')
                    result=subprocess.run([str(binary)],env=env,timeout=10,check=True,capture_output=True,text=True)
                    end=gpu_state()
                    if end['temperature_c']>75:
                        raise RuntimeError('Device thermal limit')
                    report=dict(status='pass',checks=json.loads(result.stdout),build=record['source_commit'],
                                source_sha256=digest(source),archive_sha256=digest(archive),driver_sha256=digest(Path(__file__)),
                                binary_sha256=digest(binary),gpu_start=start,gpu_end=end,compile=cmd)
                    (out/'check.json').write_text(json.dumps(report,indent=2)+'\n')
                    print(report['checks'])
                finally:
                    lock.seek(0)
                    lock.truncate()
                    lock.flush()


if __name__=='__main__':
    main()
