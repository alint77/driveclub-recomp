"""Run one repeatable Driveclub CPU benchmark using a separate user directory."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PLAY = ROOT.parent / 'play-ivy'
RUNTIME = PLAY / 'runtime'
PREP = PLAY / 'data' / 'prep'
LIVE_USER = PLAY / 'data' / 'user'
CLANG = Path(r'C:\msys64\clang64\bin')
GAME = Path(r'C:\Games\DRIVECLUB')

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('label')
parser.add_argument('--exe', type=Path, default=RUNTIME / 'DriveClubGame.exe')
parser.add_argument('--seconds', type=int, default=6)  # with warmup 0: in-race seconds 0-6, before the routes diverge
parser.add_argument("--warmup", type=int, default=0)  # 0: measure from the start of the race (the first ~6-7 s are the same in every run)
parser.add_argument('--diagnostics', action='store_true')
parser.add_argument('--sample', action='store_true')
parser.add_argument('--thread-cpu', action='store_true')
parser.add_argument('--set', action='append', default=[], metavar='NAME=VALUE')
parser.add_argument('--nsys', action='store_true',
                    help='run under Nsight Systems (needs an NVTX build, out/gpu-profile, and an elevated shell); '
                         'the trace covers the first --nsys-seconds of the measurement')
parser.add_argument('--nsys-seconds', type=float, default=10)
parser.add_argument('--nvtx-level', type=int, default=1, help='1 coarse, 2 per draw, 3 draw phases')
parser.add_argument('--nsys-trace', default='nvtx,wddm', help='nsys --trace value (add vulkan for API calls)')
parser.add_argument('--nsys-hz', type=int, default=1000, help='CPU sampling frequency')
parser.add_argument('--nsys-sample', choices=('process-tree', 'none'), default='process-tree',
                    help="CPU sampling; 'none' (with --nsys-trace nvtx) needs no administrator rights, and is the "
                         'low-distortion control: on Windows sampling also traces every context switch')
parser.add_argument('--nsys-ctxsw', choices=('none', 'process-tree'), default='none',
                    help='context-switch tracing; it walks a stack at every switch, which inflated the kernel time '
                         'of the wake/sleep-heavy render threads several times over (nsys-l1-02), so off by default')
args = parser.parse_args()
NSYS = Path(r'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.6.1\target-windows-x64\nsys.exe')
TEST_USER = ROOT / ('user-diagnostics' if args.diagnostics or args.sample else 'user')

if not TEST_USER.exists():
    shutil.copytree(LIVE_USER, TEST_USER, ignore=shutil.ignore_patterns('benchmark', 'log', 'captures'))
exe = args.exe.resolve(strict=True)
if exe.parent != RUNTIME:
    # Load the same game DLLs as the deployed build.
    for name in ('driveclub_dlss.dll', 'nvngx_dlss.dll', 'nvngx_dlssg.dll'):
        dst = exe.parent / name
        if not dst.exists():
            shutil.copy2(RUNTIME / name, dst)

run = ROOT / 'runs' / args.label
run.mkdir(parents=True, exist_ok=False)
result = run / 'result.txt'
env = {key: value for key, value in os.environ.items() if not key.startswith('BB_')}
env.update({
    'PATH': os.pathsep.join(map(str, (RUNTIME, CLANG, env.get('PATH', '')))),
    'BB_AA': 'dlss',
    'BB_AA_SCALE': 'performance',
    'BB_DLSS_MODEL': 'e',
    'BB_UPSCALER': 'fsr3',
    'BB_ANISO': '16',
    'BB_MIRROR_RATE': '1',
    'BB_FPS_LIMIT': '1000',
    'BB_PRESENT_MODE': 'Immediate',
    'BB_FULLSCREEN': '1',
    'BB_LANGUAGE': '1',
    'BB_FRAME_GEN': 'off',
    'BB_REFLEX': 'off',
    'BB_NEURAL': '0',
    'BB_CAMERA_PATCH': '1',
    'BB_CAMERA_SHAKE': '100',
    'BB_LOCK_HORIZON': '0',
    'BB_ENV_TIMELAPSE': '0',
    'BB_MOTION_BLUR_REFERENCE': 'slow',
    'BB_TEXTURE_REPETITION': '0',
    'BB_BUTTON_PROMPTS': 'auto',
    'BB_PLAYSTATION_BUTTONS': 'ps4',
    'BB_RAINDROP_RES': '2',
    'BB_RAINDROP_HQ_FMT': '0',
    'BB_SAMPLE_LOCATIONS': '1',
    'BB_DMEM_MB': '10056',
    'BB_GPU_USER_DIR': str(TEST_USER),
    'BB_CONFIG': str(TEST_USER / 'driveclub.ini'),
    'BB_TOGGLE_FILE': str(TEST_USER / 'toggles.txt'),
    'BB_BENCHMARK': (
        'track=canada_road_circuit_02_n,car=fe_458,mode=Race,tod=18,weather=Overcast,'
        f'rain=Heavy,laps=20,warmup={args.warmup},seconds={args.seconds},timeout=180'
    ),
    'BB_BENCHMARK_OUT': str(result),
    'VK_LOADER_LAYERS_DISABLE': '~implicit~,VK_LAYER_AMD_switchable_graphics',
})
if args.diagnostics:
    env.update({
        'BB_FRAME_STATS': '1',
        'BB_FRAME_TRACE': str(run / 'frame_trace.txt'),
        'BB_FRAME_LOG': str(run / 'frame_log.txt'),
    })
if args.sample:
    env['BB_PROFILE'] = '1'
for override in args.set:
    key, sep, value = override.partition('=')
    if not sep or not key.startswith('BB_'):
        parser.error(f'invalid override {override!r}')
    env[key] = value

cmd = [str(exe), str(PREP / 'boot-linked.bin'),
       '--content-profile', str(PREP / 'content.bin'),
       '--patches', str(PREP / 'patches.bin'),
       '--app0', str(GAME / 'update'), '--app0-base', str(GAME / 'game'),
       '--user', str(TEST_USER), '--mods', str(PLAY / 'mods'),
       '--mods', str(PLAY / 'data' / 'graphics'), '--stub-unresolved']
if args.nsys:
    if args.nsys_seconds + 2 > args.seconds:
        parser.error('--seconds must exceed --nsys-seconds by 2 s or more (the capture must end before the exit)')
    env['BB_NVTX'] = str(args.nvtx_level)
    env['BB_NVTX_CAPTURE_S'] = f'{args.nsys_seconds:g}'
    # Symbols: resolution is off by default on Windows; the profiling build's PDB sits next to its exe.
    # stop-shutdown: with 'stop' the game stopped presenting once the capture ended (first capture,
    # nsys-l1-01), and the benchmark gave up after 30 s without frames.
    cmd = [str(NSYS), 'profile', '--output', str(run / 'trace'), '--force-overwrite=true',
           f'--trace={args.nsys_trace}', f'--sample={args.nsys_sample}', f'--cpuctxsw={args.nsys_ctxsw}',
           f'--sampling-frequency={args.nsys_hz}',
           '--resolve-symbols=true', f'--debug-symbols={exe.parent}',
           '--capture-range=nvtx', '--nvtx-capture=capture@bb', '--capture-range-end=stop-shutdown',
           *cmd]
(run / 'settings.txt').write_text('\n'.join([
    subprocess.list2cmdline(cmd),
    *[f'{key}={value}' for key, value in sorted(env.items()) if key.startswith('BB_')],
]), encoding='utf-8')
with (run / 'game.log').open('wb') as log:
    start = time.monotonic()
    with subprocess.Popen(cmd, cwd=RUNTIME, env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
        print(f'{args.label}: PID {proc.pid} | {run}', flush=True)
        monitor = subprocess.Popen(
            [sys.executable, str(ROOT / "thread-cpu.py"), str(proc.pid), str(run / "thread_cpu.csv")]
        ) if args.thread_cpu else None
        try:
            rc = proc.wait(195 + (300 if args.nsys else 0))  # nsys writes the report after the run
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        finally:
            if monitor:
                try:
                    monitor.wait(5)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()
    print(f'{args.label}: exit {rc} in {time.monotonic() - start:.1f}s')
if result.is_file():
    print(result.read_text(encoding='utf-8'))
elif args.nsys and (run / 'trace.nsys-rep').is_file():
    print(f'{args.label}: trace {run / "trace.nsys-rep"} (no benchmark result: nsys ends the game after the capture)')
else:
    raise SystemExit(f'No benchmark result. See {run / "game.log"}')

