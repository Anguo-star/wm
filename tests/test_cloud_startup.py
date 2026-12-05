"""Exercise cloud dispatch without a GPU, Swift install, or training data."""
import json
import os
import shlex
from pathlib import Path
import subprocess
import sys
import venv

import pytest


STARTUP = Path(__file__).resolve().parents[1] / 'scripts/run_train.sh'
KEYS = ['NPROC_PER_NODE', 'NNODES', 'NODE_RANK', 'MASTER_ADDR', 'MASTER_PORT',
        'NCCL_SOCKET_IFNAME', 'GLOO_SOCKET_IFNAME', 'NCCL_IB_GID_INDEX',
        'NCCL_IB_TC', 'NCCL_IB_DISABLE', 'NCCL_IB_HCA', 'LD_LIBRARY_PATH', 'SWIFT_DIR',
        'work_dir', 'run_shell_script', 'WM_PLATFORM_LAUNCH']
CAPTURE_TASK = '''import json, os, sys
from pathlib import Path
keys = json.loads(os.environ['CAPTURE_KEYS'])
Path(os.environ['CAPTURE_PATH']).write_text(json.dumps({
    'argv': sys.argv[1:], 'cwd': os.getcwd(), 'prefix': sys.prefix,
    'env': {k: os.environ.get(k) for k in keys}}))
'''


@pytest.fixture
def job(tmp_path):
    root = tmp_path / 'wm project'
    (root / 'scripts').mkdir(parents=True)
    (root / 'trainer').mkdir()
    (root / 'swift-src/swift').mkdir(parents=True)
    venv.EnvBuilder(with_pip=False).create(root / 'venv')
    (root / 'venv/.wm-ready').touch()
    (root / 'scripts/wm_env.sh').write_text(STARTUP.with_name('wm_env.sh').read_text())
    capture = tmp_path / 'result.json'
    task = CAPTURE_TASK + "sys.exit(int(os.environ.get('TEST_EXIT_CODE', '0')))\n"
    (root / 'trainer/fineart.py').write_text(task)
    custom_dir = tmp_path / 'job directory'
    custom_dir.mkdir()
    (custom_dir / 'custom task.sh').write_text(f'python - "$@" <<\'PY\'\n{task}PY\n')
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('WM_', 'NCCL_', 'GLOO_'))
           and k not in KEYS + ['TRAINER', 'PYTHONHOME',
                                'MA_NUM_HOSTS', 'MA_NUM_GPUS', 'VC_TASK_INDEX',
                                'VC_WORKER_HOSTS', 'VC_MASTER_PORT']}
    env.update(WM_ROOT=str(root), WM_NETWORK_PROFILE='default',
               WM_VENV=str(root / 'venv'), SWIFT_DIR=str(root / 'swift-src'),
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
    proc = launch(job, args, work_dir=work.name, WM_RUN_SHELL_SCRIPT='custom task.sh',
                  TEST_EXIT_CODE='17', LD_LIBRARY_PATH=libraries)
    assert proc.returncode == 17, proc.stderr
    data = result(job)
    assert data['argv'] == args
    assert data['cwd'] == str(work)
    assert data['env']['work_dir'] == work.name
    assert data['prefix'] == str(root / 'venv')
    assert 'python3.10' not in data['env']['LD_LIBRARY_PATH']
    assert '/usr/local/cuda/compat/lib' in data['env']['LD_LIBRARY_PATH']
    assert '/opt/custom/lib' in data['env']['LD_LIBRARY_PATH']
    assert not (work / 'must-not-exist').exists()


def test_default_dispatch(job):
    proc = launch(job)
    assert proc.returncode == 0, proc.stderr
    data = result(job)
    assert data['cwd'] == str(job[1].parent)
    assert data['env']['NPROC_PER_NODE'] == '1'
    assert data['env']['NNODES'] == '1'
    assert data['env']['NODE_RANK'] == '0'
    assert data['env']['MASTER_ADDR'] == '127.0.0.1'


def test_platform_parameter_cannot_select_a_training_task(job):
    proc = launch(job, run_shell_script='/missing/train.sh')
    assert proc.returncode == 0, proc.stderr
    assert 'trainer/fineart.py' in proc.stdout
    env = result(job)['env']
    assert env['run_shell_script'] == '/missing/train.sh'
    assert env['WM_PLATFORM_LAUNCH'] == '0'


@pytest.mark.parametrize('args', [[], ['--TRAINER=alternate'], ['--trainer', 'alternate']])
def test_trainer_selection_and_argument_forwarding(job, args):
    root, _, _, _ = job
    (root / 'trainer/alternate.py').write_text(CAPTURE_TASK + 'sys.exit(17)\n')
    proc = launch(job, ['--label', 'two words', *args, '--', '--TRAINER=passed_through'],
                  TRAINER='missing' if args else 'alternate', SWIFT_DIR=str(root / 'unused-swift'))
    assert proc.returncode == 17, proc.stderr
    assert result(job)['argv'] == ['--label', 'two words', '--', '--TRAINER=passed_through']


@pytest.mark.parametrize(('args', 'error'), [
    (['--TRAINER=missing'], "Unknown trainer 'missing'"),
    (['--TRAINER=../other'], 'Invalid trainer name'),
    (['--TRAINER'], 'Missing value for --TRAINER'),
])
def test_invalid_trainer_fails_without_dispatch(job, args, error):
    proc = launch(job, args)
    assert proc.returncode != 0
    assert error in proc.stderr
    assert not job[2].exists()


def test_fp8_selects_its_environment_before_configuring_cuda(job):
    root, _, _, env = job
    env.pop('WM_VENV')
    env.pop('SWIFT_DIR')
    runtime = root / 'runtime'
    fp8 = runtime / 'envs/swift-fp8-py312'
    fp8.parent.mkdir(parents=True)
    (fp8.parent / 'swift-py311').symlink_to(root / 'venv')
    venv.EnvBuilder(with_pip=False).create(fp8)
    (fp8 / '.wm-ready').touch()
    (root / 'code/ms-swift-qwen4/swift').mkdir(parents=True)
    (root / 'code/ms-swift/swift').mkdir(parents=True)
    overrides = dict(WM_AG_DATA=str(root), WM_RUNTIME=str(runtime))

    proc = launch(job, ['--TRAIN_PRECISION=fp8'], **overrides)
    assert proc.returncode == 0, proc.stderr
    assert result(job)['prefix'] == str(fp8)
    assert result(job)['env']['SWIFT_DIR'] == str(root / 'code/ms-swift-qwen4')

    proc = launch(job, ['--TRAIN_PRECISION', 'bf16'], TRAIN_PRECISION='fp8', **overrides)
    assert proc.returncode == 0, proc.stderr
    assert result(job)['env']['SWIFT_DIR'] == str(root / 'code/ms-swift')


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


def test_multinode_from_cce(job):
    proc = launch(job, MA_NUM_HOSTS='2', MA_NUM_GPUS='8', VC_TASK_INDEX='1',
                  VC_WORKER_HOSTS='worker0, worker1', VC_MASTER_PORT='29519')
    assert proc.returncode == 0, proc.stderr
    env = result(job)['env']
    assert [env[key] for key in KEYS[:5]] == ['8', '2', '1', 'worker0', '29519']


def test_training_preset_and_explicit_overrides(tmp_path):
    groups = tmp_path / 'groups'
    groups.mkdir()
    (groups / 'groups.json').write_text('{}')
    model = tmp_path / 'local model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    swift = tmp_path / 'swift-src'
    (swift / 'swift').mkdir(parents=True)
    runtime = tmp_path / 'venv'
    venv.EnvBuilder(with_pip=False).create(runtime)
    (runtime / '.wm-ready').touch()
    env = {'PATH': os.environ['PATH'], 'SWIFT_DIR': str(swift), 'FINEART_GROUPS_DIR': str(groups),
           'MODEL_DIR': str(model), 'SAVE_DIR': str(tmp_path / 'output'), 'WM_VENV': str(runtime)}

    def argv(*args, **overrides):
        proc = subprocess.run(['bash', str(STARTUP), '--dry-run', *args], cwd=tmp_path,
                              env={**env, **overrides}, capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr
        return shlex.split(proc.stdout.splitlines()[-1])

    defaults = argv()
    assert defaults[1:4] == ['-m', 'swift.cli.main', 'sft']
    assert Path(defaults[4]).name == 'fineart_sft.yaml'
    assert not {'--save_steps', '--eval_steps', '--learning_rate'}.intersection(defaults)
    numeric_loss = argv('--NUM_LOSS_WEIGHT=0.3')
    assert numeric_loss[numeric_loss.index('--loss_type') + 1] == 'fineart_num_loss'
    assert str(STARTUP.parents[1] / 'loss/fineart_num_loss.py') in numeric_loss
    overrides = argv('--SAVE_INTERVAL=25', '--OPTIMIZER', 'adamw_torch',
                     EVAL_INTERVAL='50', LEARNING_RATE='0.00002')
    for flag, value in (('--save_steps', '25'), ('--eval_steps', '50'),
                        ('--optim', 'adamw_torch'), ('--learning_rate', '0.00002')):
        assert overrides[overrides.index(flag) + 1] == value
    fp8 = argv('--FP8_RECIPE=tensorwise', '--OPTIMIZER=adam', '--EVAL_INTERVAL', '40',
               TRAIN_PRECISION='fp8', SAVE_INTERVAL='20')
    assert fp8[1:4] == ['-m', 'swift.cli._megatron.main', 'sft']
    assert Path(fp8[4]).name == 'fineart_megatron.yaml'
    assert fp8[fp8.index('--optimizer') + 1] == 'adam'
    assert fp8[fp8.index('--fp8_format') + 1] == 'hybrid'
    assert fp8[fp8.index('--save_steps') + 1] == '20'
    assert fp8[fp8.index('--eval_steps') + 1] == '40'
    assert fp8[fp8.index('--num_train_epochs') + 1] == '1'
    mix = argv('--TRAIN_PRECISION=fp8', '--TRAIN_DATASETS=fineart_train#8,honey_vqa#2',
               '--LOG_BACKEND=tensorboard,swanlab', '--SWANLAB_PROJECT=wmLLM',
               '--INTERLEAVE_PROB=0.8,0.2', '--STOPPING_STRATEGY=all_exhausted',
               SWANLAB_EXP_NAME='mix_trial', SWANLAB_API_KEY='test-key-never-in-argv',
               VAL_DATASETS='fineart_val#2,vqa_val.jsonl')
    assert mix[mix.index('--dataset') + 1:mix.index('--val_dataset')] == ['fineart_train#8', 'honey_vqa#2']
    assert mix[mix.index('--val_dataset') + 1:mix.index('--split_dataset_ratio')] == ['fineart_val#2', 'vqa_val.jsonl']
    assert str(STARTUP.parents[1] / 'dataset/swift_honeydata.py') in mix
    assert mix[mix.index('--report_to') + 1:mix.index('--interleave_prob')] == ['tensorboard', 'swanlab']
    assert mix[mix.index('--interleave_prob') + 1:mix.index('--stopping_strategy')] == ['0.8', '0.2']
    assert mix[mix.index('--stopping_strategy') + 1] == 'all_exhausted'
    assert mix[mix.index('--swanlab_project') + 1] == 'wmLLM'
    assert mix[mix.index('--swanlab_exp_name') + 1] == 'mix_trial'
    assert 'test-key-never-in-argv' not in mix
    rejected = subprocess.run(['bash', str(STARTUP), '--dry-run', '--SWANLAB_API_KEY=test-secret'],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert rejected.returncode == 2 and 'secret environment variable' in rejected.stderr
    assert 'test-secret' not in rejected.stdout + rejected.stderr
    from trainer.fineart import build_launch

    child_env = dict(env, WM_ROOT=str(STARTUP.parents[1]), WM_DATA_ROOT=str(tmp_path),
                     TRAIN_PRECISION='fp8', SWANLAB_PROJECT='wmLLM', SWANLAB_EXP_NAME='mix trial',
                     SWANLAB_API_KEY='test-key')
    build_launch(child_env, [])
    assert not {'SWANLAB_PROJECT', 'SWANLAB_EXP_NAME'}.intersection(child_env)
    assert child_env['SWANLAB_API_KEY'] == 'test-key'
    limited = argv('--TRAIN_PRECISION=fp8', '--MAX_STEPS=1')
    assert limited[limited.index('--train_iters') + 1] == '1'
    assert '--num_train_epochs' not in limited
    assert '--num_train_epochs' not in argv('--TRAIN_PRECISION=fp8', '--train_iters=1')

    output = tmp_path / 'local output'
    runtime = tmp_path / 'runtime'
    cloud = argv('--wm_share=/mnt/data', run_shell_script=str(STARTUP), SAVE_DIR='',
                 OUTPUT_DIR=str(output), WM_RUNTIME=str(runtime))
    assert cloud[cloud.index('--ignore_args_error') + 1] == 'true'
    assert Path(cloud[cloud.index('--output_dir') + 1]).parent == runtime / 'outputs'
    local = argv(run_shell_script='/missing/train.sh', SAVE_DIR='', OUTPUT_DIR=str(output))
    assert '--ignore_args_error' not in local
    assert Path(local[local.index('--output_dir') + 1]) == output


@pytest.mark.parametrize('settings', [
    {'NNODES': '2'}, {'NNODES': '2', 'NODE_RANK': '1'},
    {'NNODES': '2', 'NODE_RANK': '2', 'MASTER_ADDR': '10.0.0.8'},
    {'NPROC_PER_NODE': '0'}, {'MASTER_PORT': '70000'},
    {'WM_NETWORK_PROFILE': 'invalid'}, {'WM_SOCKET_IFNAME': '__wm_missing_interface__'},
    {'WM_RUN_SHELL_SCRIPT': '/missing/train.sh'}, {'WM_RUN_SHELL_SCRIPT': str(STARTUP)},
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
def test_platform_entry_selects_trainer_without_recursion(job, custom):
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
    launcher = work.parent / 'scripts/run_train.sh'
    launcher.parent.mkdir()
    launcher.write_text(STARTUP.read_text())
    env = {**env, 'work_dir': str(work.parent), 'run_shell_script': 'scripts/run_train.sh'}
    if custom:
        env['WM_RUN_SHELL_SCRIPT'] = str(work / 'custom task.sh')
        env['TEST_EXIT_CODE'] = '17'
    proc = subprocess.run(['bash', str(legacy), '--TRAINER=fineart', '--label', 'two words'], env=env,
                          text=True, capture_output=True, timeout=30)
    assert proc.returncode == (17 if custom else 0), proc.stderr
    data = result(job)
    assert data['argv'] == ['--label', 'two words']
    assert data['env']['run_shell_script'] == 'scripts/run_train.sh'
    assert data['env']['work_dir'] == str(work.parent)
    assert data['env']['WM_PLATFORM_LAUNCH'] == '1'
    assert data['env']['NCCL_IB_GID_INDEX'] is None  # default profile cleared old preset
    assert 'python3.10' not in data['env']['LD_LIBRARY_PATH']


def test_relocated_environment_is_cleaned_up_after_training(job):
    root, _, _, _ = job
    runtime = root / 'runtime'
    python_name = f'python{sys.version_info.major}.{sys.version_info.minor}'
    python_root = runtime / 'python/standalone/bin'
    python_root.mkdir(parents=True)
    (python_root / python_name).symlink_to(Path(sys.executable).resolve())
    venv_python = root / 'venv/bin/python'
    venv_python.unlink()
    venv_python.symlink_to(f'/unmounted/runtime/python/standalone/bin/{python_name}')

    proc = launch(job, WM_RUNTIME=str(runtime), TEST_EXIT_CODE='17')
    assert proc.returncode == 17, proc.stderr
    assert 'Using relocated Swift environment' in proc.stdout
    prefix = Path(result(job)['prefix'])
    assert prefix != root / 'venv'
    assert not prefix.exists()


@pytest.mark.parametrize(('cloud', 'save_dir_source'), [
    (True, None), (True, 'cli'), (True, 'env'), (False, None),
])
def test_fineart_ignores_unneeded_cloud_parameters(tmp_path, cloud, save_dir_source):
    script = STARTUP.with_name('build_fineart_fast_batch.sh')
    groups = tmp_path / 'groups'
    groups.mkdir()
    (groups / 'groups.json').write_text('{}')
    (groups / 'group-6.txt').write_text('data/chunk-000/file-003.parquet\n')
    assets = tmp_path / 'geometry assets'
    assets.mkdir()
    (assets / 'joint_mapping.json').write_text('{}')
    model = tmp_path / 'template processor'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    python = tmp_path / 'python stub'
    python.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    python.chmod(0o755)
    output = tmp_path / 'group 6 output'
    platform_arg_output = tmp_path / 'platform arg output'
    platform_env_output = tmp_path / 'platform env output'
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('WM_', 'FINEART_'))
           and key not in ('work_dir', 'run_shell_script', 'group', 'SAVE_DIR')}
    env.update(FINEART_GROUPS_DIR=str(groups), FINEART_ASSETS_DIR=str(assets),
               FINEART_TEMPLATE_MODEL=str(model), WM_GEOMETRY_PYTHON=str(python),
               WM_SWIFT_PYTHON=str(python), OUTPUT_DIR=str(platform_env_output))
    if cloud:
        legacy = tmp_path / 'legacy startup.sh'
        legacy.write_text('cd -- "$work_dir"\nbash "$run_shell_script" "$@"\n')
        env.update(work_dir=str(script.parents[1]), run_shell_script=str(script))
        script = legacy

    command = [
        'bash', str(script), '--wm_share=/mounted/data',
        '--new_mount.unlisted', '/another mount = 1', 'platform_job=metadata',
        '--unlisted-flag', 'group=6', '--OUTPUT_DIR', str(platform_arg_output),
        '--FINEART_WORKERS=96',
    ]
    if save_dir_source == 'cli':
        command.append(f'--SAVE_DIR={output}')
    if save_dir_source == 'env':
        env['SAVE_DIR'] = str(output)
    proc = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)

    assert not platform_arg_output.exists()
    assert not platform_env_output.exists()

    if not cloud:
        assert proc.returncode == 2
        assert 'Unknown option --wm_share' in proc.stderr
        assert not output.exists()
        return

    assert proc.returncode == 0, proc.stderr
    assert ('Ignored cloud metadata: --wm_share --new_mount.unlisted '
            'platform_job --unlisted-flag --OUTPUT_DIR') in proc.stdout
    args = proc.stdout.splitlines()
    assert args[args.index('--parquet-list') + 1] == str(groups / 'group-6.txt')
    expected_output = output if save_dir_source else groups / 'runs/group-6'
    assert args[args.index('--out') + 1] == str(expected_output / 'events')
    assert args[args.index('--workers') + 1] == '96'
