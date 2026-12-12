#!/usr/bin/env python3
"""Run on flint-1063 only; serialize and record PLK110 bring-up operations."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time

ROOT = Path('/home/yuanyiyan/heteroloop_v1_build')
PHONE = '/data/local/tmp/heteroloop_v1'
ADB = ['/opt/flint/platform-tools/adb', '-s', '127.0.0.1:15002']
PATTERN = re.compile(r'llama|ouro|htp|heteroloop|bench|infer|legato|qwen', re.I)


def adb(*args, check=True):
    result = subprocess.run(ADB + list(args), text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=900 if args[0] in ('push', 'pull') else 90)
    if check and result.returncode:
        raise RuntimeError(result.stdout)
    return result.stdout


def snapshot(label, directory):
    thermal = adb('shell', 'dumpsys thermalservice')
    mem = adb('shell', 'cat /proc/meminfo')
    processes = adb('shell', 'ps -A -o PID,PPID,ARGS')
    directory.joinpath(label + '.thermal.txt').write_text(thermal)
    directory.joinpath(label + '.meminfo.txt').write_text(mem)
    directory.joinpath(label + '.ps.txt').write_text(processes)
    # Use current HAL temperatures, never cached override/history entries.
    current = thermal.split('Current temperatures from HAL:')[-1].split('Current cooling devices')[0]
    zones = {}
    for value, name in re.findall(r'Temperature\{mValue=([-\d.]+),\s*mType=\d+,\s*mName=([^,}]+)', current):
        zones[name] = float(value)
    status = re.search(r'Thermal Status:\s*(\d+)', thermal)
    available = re.search(r'^MemAvailable:\s*(\d+) kB', mem, re.M)
    def maximum(term):
        values = [value for name, value in zones.items() if term in name.lower()]
        return max(values) if values else None
    record = dict(label=label, timestamp=time.time(), battery=maximum('battery'),
                  skin=maximum('skin'), max_nsp=maximum('nsp'),
                  thermal_status=int(status[1]) if status else None,
                  mem_available_kib=int(available[1]) if available else None, zones=zones)
    directory.joinpath(label + '.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)
    return record, processes


def safe(record):
    return (record['thermal_status'] in (0, 1) and record['mem_available_kib'] is not None
            and record['mem_available_kib'] >= 1536 * 1024
            and all(record[k] is not None and math.isfinite(record[k]) and 0 <= record[k] <= limit
                    for k, limit in [('battery', 40.5), ('skin', 43.0), ('max_nsp', 60.0)]))


def verify_inventory(raw, expected):
    actual = {}
    for line in raw.splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2 or not re.fullmatch('[0-9a-f]{64}', parts[0]) or parts[1] in actual:
            raise ValueError('Invalid/duplicate package inventory')
        actual[parts[1]] = parts[0]
    if actual != expected:
        raise RuntimeError('Device/host package hash mismatch')
    return len(actual)


def foreign(processes, own_pid=None, allow_helpers=False):
    matches = []
    parent_column = 'PPID' in processes.splitlines()[0] if processes.splitlines() else False
    for line in processes.splitlines()[1:]:
        fields = line.strip().split(None, 2 if parent_column else 1)
        if len(fields) != (3 if parent_column else 2):
            continue
        command = fields[-1]
        # Explicit user authorization on 2026-12-11: this exact OEM statistics
        # process name only. No substring/prefix exemption and never terminate it.
        if command == 'com.oplus.statistics.rom:infer1':
            continue
        # A thermal sampler forks briefly under the CLI name before exec. Only
        # direct children of a verified owned executable qualify, never peers.
        helper = (allow_helpers and parent_column and fields[1] == own_pid and
                  (command in ('[heteroloop_andr]', '[dumpsys]', 'dumpsys thermalservice') or
                   command.startswith('./heteroloop_android_cli ') or
                   command == '/system/bin/dumpsys thermalservice'))
        if PATTERN.search(command) and fields[0] != own_pid and not helper:
            matches.append(line)
    if matches:
        raise RuntimeError('Foreign inference process; never killed: ' + '\n'.join(matches))


def main():
    import fcntl
    def interrupted(signum, _frame):
        raise RuntimeError('Bring-up interrupted by signal ' + str(signum))
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['probe', 'stage', 'run', 'inventory', 'cleanup'])
    parser.add_argument('--label', default='initial')
    parser.add_argument('--mode', default='unit', choices=['weight_audit', 'unit', 'e1_equiv', 'e4_qos', 'e52_toolwait', 'e6_matrix', 'generate', 'baseline', 'accuracy'])
    parser.add_argument('--prompt-file', default='prompts/smoke.txt')
    parser.add_argument('--extra', nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.label):
        raise ValueError('Label must be a single filename component')
    if not re.fullmatch(r'prompts/[A-Za-z0-9_-]+\.txt', args.prompt_file):
        raise ValueError('Prompt file must be inside prompts/*.txt')
    allowed = {'--ablation', '--experiment', '--config', '--fixed-output-depth', '--tool-window-ms', '--max-new-tokens', '--tool-result-file', '--warmup-tokens', '--measure-tokens', '--baseline-order', '--dataset-file', '--max-examples', '--accuracy-kind', '--token-exit-config', '--e1-recovery-lane'}
    allowed.update({'--tool-call-tokens', '--htp-baseline', '--foreground-socket'})
    baseline = None
    if len(args.extra) % 2:
        raise ValueError('Expected flag/value pairs')
    for flag, value in zip(args.extra[::2], args.extra[1::2]):
        if flag not in allowed:
            raise ValueError('Unsupported bring-up override: ' + flag)
        if flag == '--foreground-socket' and value != 'fg.sock':
            raise ValueError('Use the dedicated fg.sock inside the device directory')
        if flag == '--htp-baseline':
            if baseline or not re.fullmatch(r'profiles/htp_clean_[A-Za-z0-9_-]+\.json', value):
                raise ValueError('Expected a single packaged HTP reference')
            baseline = value
        if flag == '--tool-call-tokens' and (not re.fullmatch(r'[1-9][0-9]{0,3}',value) or int(value)>2048):
            raise ValueError('Invalid tool call budget')
        if flag == '--config' and not re.fullmatch(r'configs/[A-Za-z0-9_-]+\.json', value):
            raise ValueError('Config must stay inside the dedicated package')
        if flag == '--tool-result-file' and not re.fullmatch(r'prompts/[A-Za-z0-9_-]+\.txt', value):
            raise ValueError('Tool text must stay inside prompts/*.txt')
        if flag == '--dataset-file' and not re.fullmatch(r'prompts/[A-Za-z0-9_-]+\.jsonl', value):
            raise ValueError('Accuracy data must stay inside prompts/*.jsonl')
        if flag == '--token-exit-config' and not re.fullmatch(r'experiments/token_exit/[A-Za-z0-9_-]+\.json',value):
            raise ValueError('Token exit policy must stay inside the dedicated package')
    if socket.gethostname() != 'flint-1063' or Path.cwd().resolve() != ROOT:
        raise RuntimeError('Wrong host or isolated working directory')
    directory = ROOT / 'results' / args.label
    directory.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'device-15002.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.seek(0)
        lock.truncate()
        lock.write(json.dumps(dict(pid=os.getpid(), host=socket.gethostname(), label=args.label)))
        lock.flush()
        try:
            identity = adb('shell', 'getprop ro.product.model').strip()
            directory.joinpath('identity.txt').write_text(identity)
            if identity != 'PLK110':
                raise RuntimeError('Unexpected device: ' + identity)
            record, processes = snapshot('start', directory)
            foreign(processes)
            if args.action == 'probe':
                return
            if not safe(record):
                raise RuntimeError('Thermal guard paused operation; unsafe or unknown measurement')
            if args.action == 'inventory':
                raw = adb('shell', 'cd ' + PHONE +
                    ' && sha256sum heteroloop_android_cli heteroloop_replay lib/*.so ouro-q4.gguf profiles/*.json configs/*.json prompts/*.txt prompts/*.jsonl')
                directory.joinpath('package.sha256').write_text(raw)
                package = ROOT / 'package'
                expected = {}
                for pattern in ('heteroloop_android_cli', 'heteroloop_replay', 'lib/*.so', 'ouro-q4.gguf', 'profiles/*.json', 'configs/*.json', 'prompts/*.txt', 'prompts/*.jsonl'):
                    for path in package.glob(pattern):
                        h = hashlib.sha256()
                        with path.open('rb') as stream:
                            for block in iter(lambda: stream.read(8*1024*1024), b''):
                                h.update(block)
                        expected[path.relative_to(package).as_posix()] = h.hexdigest()
                count = verify_inventory(raw, expected)
                directory.joinpath('package_verified.json').write_text(json.dumps(dict(matched_files=count)))
                directory.joinpath('cl-cache.txt').write_text(adb('shell',
                    'if [ -d ' + PHONE + '/.cl_cache ]; then find ' + PHONE + '/.cl_cache -type f; du -sk ' + PHONE + '/.cl_cache; else echo CACHE_NOT_CREATED; fi'))
                return
            if args.action == 'stage':
                adb('shell', 'mkdir -p ' + PHONE)
                adb('push', '--sync', str(ROOT / 'package') + '/.', PHONE + '/')
                adb('shell', 'chmod 755 ' + PHONE + '/heteroloop_android_cli ' + PHONE + '/heteroloop_replay')
                return
            if args.action == 'cleanup':
                # Only files staged by this runner, within its dedicated directory.
                adb('shell', 'rm -rf ' + PHONE)
                directory.joinpath('cleanup.txt').write_text(adb('shell',
                    'test ! -e ' + PHONE + ' && echo REMOVED'))
                return
            import shlex
            if baseline:
                package = ROOT / 'package'
                manifest = json.loads((package / 'demo_build.json').read_text())
                names = ['heteroloop_android_cli', 'ouro-q4.gguf', 'lib/libggml-htp-v81.so']
                expected = {name: manifest['package_sha256'][name] for name in names}
                for name in [baseline, 'demo_build.json']:
                    expected[name] = hashlib.sha256((package / name).read_bytes()).hexdigest()
                raw = adb('shell', 'cd ' + PHONE + ' && sha256sum ' + shlex.join(list(expected)))
                verify_inventory(raw, expected)
                directory.joinpath('baseline.sha256').write_text(raw)
                record, processes = snapshot('after-baseline-verification', directory)
                foreign(processes)
                if not safe(record):
                    raise RuntimeError('Unsafe or unknown conditions after HTP reference verification')
            command = ['./heteroloop_android_cli', '--model', 'ouro-q4.gguf', '--profile',
                       'profiles/plk110_sm8850_ouro14_q4.json', '--mode', args.mode,
                       '--capacity', '512', '--prompt-file', args.prompt_file, '--output',
                       args.label + '.jsonl'] + args.extra
            env = ('export LD_LIBRARY_PATH="$PWD/lib:/system/lib64:/vendor/lib64"; '
                   'export GGML_HEXAGON_LIBHTP_DIR="$PWD/lib"; '
                   'export ADSP_LIBRARY_PATH="$PWD/lib;/vendor/lib/rfsa/adsp;/dsp"; '
                   'export GGML_HEXAGON_ARCH=81; '
                   'export GGML_OPENCL_KERNEL_CACHE_DIR="$PWD/.cl_cache"; ')
            shell = 'set -eu; cd ' + PHONE + '; ' + env + 'echo $$ > run.pid; exec ' + shlex.join(command)
            started = time.monotonic()
            with directory.joinpath('console.log').open('w') as console:
                process = subprocess.Popen(ADB + ['shell', shell], stdout=console, stderr=subprocess.STDOUT)
                pid = None
                try:
                    while process.poll() is None:
                        time.sleep(2)
                        pid = adb('shell', 'cat ' + PHONE + '/run.pid', check=False).strip()
                        own_exe = (adb('shell', 'readlink /proc/' + pid + '/exe', check=False).strip()
                                   if pid.isdigit() else '')
                        record, processes = snapshot('sample-' + str(round(time.monotonic() - started)), directory)
                        foreign(processes, pid, own_exe == PHONE + '/heteroloop_android_cli')
                        if not safe(record) or time.monotonic() - started > 1800:
                            raise RuntimeError('Thermal guard/timeout interrupted owned run')
                        if pid.isdigit():
                            directory.joinpath('smaps-' + str(round(time.monotonic() - started)) + '.txt').write_text(
                                adb('shell', 'cat /proc/' + pid + '/smaps_rollup', check=False))
                finally:
                    if process.poll() is None and pid and pid.isdigit():
                        exe = adb('shell', 'readlink /proc/' + pid + '/exe', check=False).strip()
                        if exe == PHONE + '/heteroloop_android_cli':
                            adb('shell', 'kill -TERM ' + pid)
                            try:
                                process.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                if adb('shell', 'readlink /proc/' + pid + '/exe', check=False).strip() == exe:
                                    adb('shell', 'kill -KILL ' + pid)
                        process.wait(timeout=15)
                    adb('pull', PHONE + '/' + args.label + '.jsonl', str(directory / 'events.jsonl'), check=False)
                    directory.joinpath('exit.json').write_text(json.dumps(dict(returncode=process.returncode,
                        wall_seconds=time.monotonic() - started)))
            if process.returncode:
                raise RuntimeError('Device CLI failed: ' + str(process.returncode))
        finally:
            try:
                final_record, final_processes = snapshot('end', directory)
                foreign(final_processes)
                if args.action != 'probe' and not safe(final_record):
                    raise RuntimeError('Unsafe or unknown final measurement; operation not accepted')
            finally:
                lock.seek(0)
                lock.truncate()
                fcntl.flock(lock, fcntl.LOCK_UN)


if __name__ == '__main__':
    main()
