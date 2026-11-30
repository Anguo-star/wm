"""Exercise cloud dispatch without a GPU, Swift install, or training data."""
import json
import os
from pathlib import Path
import subprocess
import venv

import pytest


STARTUP = Path(__file__).resolve().parents[1] / 'scripts/startup.sh'
KEYS = ['NPROC_PER_NODE', 'NNODES', 'NODE_RANK', 'MASTER_ADDR', 'MASTER_PORT',
        'NCCL_SOCKET_IFNAME', 'GLOO_SOCKET_IFNAME', 'NCCL_IB_GID_INDEX',
        'NCCL_IB_TC', 'NCCL_IB_DISABLE', 'NCCL_IB_HCA', 'LD_LIBRARY_PATH', 'work_dir']


@pytest.fixture
def job(tmp_path):
    root = tmp_path / 'wm project'
    (root / 'scripts').mkdir(parents=True)
    (root / 'swift-src/swift').mkdir(parents=True)
    venv.EnvBuilder(with_pip=False).create(root / 'venv')
    (root / 'venv/.wm-ready').touch()
    (root / 'scripts/wm_env.sh').write_text('''
export WM_VENV="$WM_ROOT/venv"
export SWIFT_DIR="$WM_ROOT/swift-src"
export PATH="$WM_VENV/bin:$PATH"
''')
    capture = tmp_path / 'result.json'
    stub = '''#!/usr/bin/env bash
set -eu
python - "$@" <<'PY'
import json, os, sys
from pathlib import Path
keys = json.loads(os.environ['CAPTURE_KEYS'])
Path(os.environ['CAPTURE_PATH']).write_text(json.dumps({
    'argv': sys.argv[1:], 'cwd': os.getcwd(), 'prefix': sys.prefix,
    'env': {k: os.environ.get(k) for k in keys}}))
PY
exit "${TEST_EXIT_CODE:-0}"
'''
    (root / 'scripts/train_fineart.sh').write_text(stub)
    custom_dir = tmp_path / 'job directory'
    custom_dir.mkdir()
    (custom_dir / 'custom task.sh').write_text(stub)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('WM_', 'NCCL_', 'GLOO_'))
           and k not in KEYS + ['run_shell_script', 'SWIFT_DIR', 'PYTHONHOME']}
    env.update(WM_ROOT=str(root), WM_NETWORK_PROFILE='default',
               CAPTURE_PATH=str(capture), CAPTURE_KEYS=json.dumps(KEYS))
    return root, custom_dir, capture, env


def launch(job, args=(), **overrides):
    _, work, _, env = job
    return subprocess.run(['bash', str(STARTUP), *args], env={**env, **overrides},
                          cwd=work.parent, text=True, capture_output=True, timeout=30)


def result(job):
    return json.loads(job[2].read_text())


def test_arguments_paths_exit_code_and_library_isolation(job):
    root, work, _, _ = job
    args = ['--label', 'two words', '', '$(touch must-not-exist)', "quote'", 'a;b']
    libraries = '/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/cuda/compat/lib'
    libraries += f':{root}/venv/lib/custom:/opt/custom/lib'
    proc = launch(job, args, work_dir=str(work), run_shell_script='custom task.sh',
                  TEST_EXIT_CODE='17', LD_LIBRARY_PATH=libraries)
    assert proc.returncode == 17, proc.stderr
    data = result(job)
    assert data['argv'] == args
    assert data['cwd'] == str(work)
    assert data['prefix'] == str(root / 'venv')
    assert 'python3.10' not in data['env']['LD_LIBRARY_PATH']
    assert '/usr/local/cuda/compat/lib' in data['env']['LD_LIBRARY_PATH']
    assert '/opt/custom/lib' in data['env']['LD_LIBRARY_PATH']
    assert not (work / 'must-not-exist').exists()


def test_default_dispatch(job):
    proc = launch(job)
    assert proc.returncode == 0, proc.stderr
    data = result(job)
    assert data['cwd'] == str(job[0] / 'swift-src')
    assert data['env']['NPROC_PER_NODE'] == '1'
    assert data['env']['NNODES'] == '1'
    assert data['env']['NODE_RANK'] == '0'
    assert data['env']['MASTER_ADDR'] == '127.0.0.1'


def test_cloud_defaults_preserve_explicit_overrides(job):
    proc = launch(job, WM_NETWORK_PROFILE='cloud', NCCL_SOCKET_IFNAME='=lo',
                  GLOO_SOCKET_IFNAME='lo', NCCL_IB_GID_INDEX='5', NCCL_IB_DISABLE='1')
    assert proc.returncode == 0, proc.stderr
    env = result(job)['env']
    assert env['NCCL_SOCKET_IFNAME'] == '=lo'
    assert env['GLOO_SOCKET_IFNAME'] == 'lo'
    assert env['NCCL_IB_GID_INDEX'] == '5'
    assert env['NCCL_IB_DISABLE'] == '1'
    assert env['NCCL_IB_TC'] == '128'
    assert env['NCCL_IB_HCA'] == '^=mlx5_bond_0'


def test_multinode_values_are_preserved(job):
    settings = dict(NNODES='2', NODE_RANK='1', MASTER_ADDR='10.0.0.8',
                    MASTER_PORT='29519', NPROC_PER_NODE='4')
    proc = launch(job, **settings)
    assert proc.returncode == 0, proc.stderr
    assert all(result(job)['env'][k] == v for k, v in settings.items())


@pytest.mark.parametrize('settings', [
    {'NNODES': '2'}, {'NNODES': '2', 'NODE_RANK': '1'},
    {'NNODES': '2', 'NODE_RANK': '2', 'MASTER_ADDR': '10.0.0.8'},
    {'NPROC_PER_NODE': '0'}, {'MASTER_PORT': '70000'},
    {'WM_NETWORK_PROFILE': 'invalid'}, {'WM_SOCKET_IFNAME': '__wm_missing_interface__'},
    {'run_shell_script': '/missing/train.sh'}, {'run_shell_script': str(STARTUP)},
])
def test_invalid_configuration_does_not_dispatch(job, settings):
    proc = launch(job, **settings)
    assert proc.returncode != 0
    assert '[wm-startup] ERROR:' in proc.stderr
    assert not job[2].exists()


def test_incomplete_environment_does_not_dispatch(job):
    (job[0] / 'venv/.wm-ready').unlink()
    proc = launch(job)
    assert proc.returncode != 0
    assert 'Environment is not ready' in proc.stderr
    assert not job[2].exists()


def test_help_does_not_require_mounted_environment(job):
    proc = launch(job, ['--startup-help'], WM_ROOT='/not/mounted')
    assert proc.returncode == 0
    assert 'NPROC_PER_NODE' in proc.stdout
    assert not job[2].exists()


def test_check_mode_does_not_dispatch_training(job):
    (job[0] / 'scripts/check_swift_env.py').write_text(
        'import sys\nassert sys.argv[1:] == ["--gpu"]\nprint("GPU_CHECK_INVOKED")\n')
    proc = launch(job, ['--startup-check'])
    assert proc.returncode == 0, proc.stderr
    assert 'GPU_CHECK_INVOKED' in proc.stdout
    assert not job[2].exists()


@pytest.mark.parametrize('custom', [False, True])
def test_legacy_bridge_selects_wm_without_recursion(job, custom):
    root, work, _, env = job
    # Exercise the same relevant assignments and unquoted dispatch as the old entry.
    legacy = work.parent / 'legacy_startup.sh'
    legacy.write_text('''#!/usr/bin/env bash
cd ${work_dir}
export NCCL_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME=bond0
export NCCL_IB_GID_INDEX=3
export NCCL_NET_GDR_LEVEL=AUTO
export LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}
bash ${run_shell_script} "$@"
''')
    (root / 'scripts/startup.sh').write_text(STARTUP.read_text())
    bridge = STARTUP.with_name('startup_from_legacy.sh')
    env = {**env, 'work_dir': str(work.parent), 'run_shell_script': str(bridge)}
    if custom:
        env['WM_RUN_SHELL_SCRIPT'] = str(work / 'custom task.sh')
        env['TEST_EXIT_CODE'] = '17'
    proc = subprocess.run(['bash', str(legacy), '--label', 'two words'], env=env,
                          text=True, capture_output=True, timeout=30)
    assert proc.returncode == (17 if custom else 0), proc.stderr
    data = result(job)
    assert data['argv'] == ['--label', 'two words']
    assert data['env']['NCCL_IB_GID_INDEX'] is None  # default profile cleared old preset
    assert 'python3.10' not in data['env']['LD_LIBRARY_PATH']
