"""Configure the FineART task and hand it off to Swift SFT."""

import json
import os
import re
import shlex
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


# Override names in Swift SFT and Megatron-SWIFT, in that order.
OVERRIDES = {
    "SAVE_INTERVAL": ("save_steps", "save_steps"),
    "SAVE_TOTAL_LIMIT": ("save_total_limit", "save_total_limit"),
    "EVAL_INTERVAL": ("eval_steps", "eval_steps"),
    "LOGGING_STEPS": ("logging_steps", "logging_steps"),
    "SAVE_STRATEGY": ("save_strategy", None),
    "EVAL_STRATEGY": ("eval_strategy", None),
    "LEARNING_RATE": ("learning_rate", "lr"),
    "OPTIMIZER": ("optim", "optimizer"),
    "LR_SCHEDULER_TYPE": ("lr_scheduler_type", "lr_decay_style"),
    "WEIGHT_DECAY": ("weight_decay", "weight_decay"),
    "WARMUP_RATIO": ("warmup_ratio", "lr_warmup_fraction"),
    "WARMUP_STEPS": ("warmup_steps", "lr_warmup_iters"),
    "ADAM_BETA1": ("adam_beta1", "adam_beta1"),
    "ADAM_BETA2": ("adam_beta2", "adam_beta2"),
    "ADAM_EPSILON": ("adam_epsilon", "adam_eps"),
    "MAX_GRAD_NORM": ("max_grad_norm", "clip_grad"),
    "MAX_STEPS": ("max_steps", "train_iters"),
    "NUM_TRAIN_EPOCHS": ("num_train_epochs", "num_train_epochs"),
    "MAX_LENGTH": ("max_length", "max_length"),
    "PER_DEVICE_TRAIN_BATCH_SIZE": ("per_device_train_batch_size", "micro_batch_size"),
    "PER_DEVICE_EVAL_BATCH_SIZE": ("per_device_eval_batch_size", None),
    "GRADIENT_ACCUMULATION_STEPS": ("gradient_accumulation_steps", None),
    "GLOBAL_BATCH_SIZE": (None, "global_batch_size"),
    "GRADIENT_CHECKPOINTING": ("gradient_checkpointing", None),
    "TUNER_TYPE": ("tuner_type", "tuner_type"),
    "LORA_RANK": ("lora_rank", "lora_rank"),
    "LORA_ALPHA": ("lora_alpha", "lora_alpha"),
    "DATALOADER_NUM_WORKERS": ("dataloader_num_workers", "dataloader_num_workers"),
    "DATASET_NUM_PROC": ("dataset_num_proc", "dataset_num_proc"),
    "STREAMING": ("streaming", "streaming"),
    "SEED": ("seed", "seed"),
    "LOG_BACKEND": ("report_to", "report_to"),
    "INTERLEAVE_PROB": ("interleave_prob", "interleave_prob"),
    "STOPPING_STRATEGY": ("stopping_strategy", "stopping_strategy"),
    "SWANLAB_PROJECT": ("swanlab_project", "swanlab_project"),
    "SWANLAB_EXP_NAME": ("swanlab_exp_name", "swanlab_exp_name"),
    "DEEPSPEED": ("deepspeed", None),
    "LOSS_TYPE": ("loss_type", None),
    "TENSOR_MODEL_PARALLEL_SIZE": (None, "tensor_model_parallel_size"),
    "PIPELINE_MODEL_PARALLEL_SIZE": (None, "pipeline_model_parallel_size"),
    "CONTEXT_PARALLEL_SIZE": (None, "context_parallel_size"),
    "EXPERT_MODEL_PARALLEL_SIZE": (None, "expert_model_parallel_size"),
}
SETTINGS = OVERRIDES.keys() | {
    "MODEL_DIR", "SAVE_DIR", "TRAIN_JSONL", "VAL_JSONL", "TRAIN_DATASETS", "VAL_DATASETS",
    "WM_DATA_ROOT", "FINEART_GROUPS_DIR", "HONEY_DATA_ROOT",
    "FINEART_VAL_GROUP", "FINEART_TRAIN_SAMPLES", "FINEART_VAL_SAMPLES", "FINEART_REQUIRE_PROGRESS",
    "FINEART_POSITION_UNIT", "TRAIN_CONFIG", "TRAIN_BACKEND", "TRAIN_PRECISION", "FP8_FORMAT",
    "FP8_RECIPE", "NUM_LOSS_WEIGHT", "SWIFT_DIR", "WM_SWIFT_OVERLAY", "IMAGE_MAX_TOKEN_NUM", "OMP_NUM_THREADS",
}
BACKENDS = {
    "swift": ("swift.cli.main", "fineart_sft.yaml"),
    "megatron": ("swift.cli._megatron.main", "fineart_megatron.yaml"),
}


def fail(message, code=1):
    print(message, file=sys.stderr)
    raise SystemExit(code)


def read_options(argv, env):
    if any(arg.split("=", 1)[0] in {"--SWANLAB_API_KEY", "--swanlab_api_key"} for arg in argv):
        fail("Set SWANLAB_API_KEY as a secret environment variable.", 2)
    dry_run = False
    swift_args = []
    remaining = iter(argv)
    for argument in remaining:
        if argument == "--":
            swift_args.extend(remaining)
            break
        if argument in {"--help", "-h"}:
            print("Usage: bash scripts/run_train.sh --TRAINER=fineart [--dry-run] [--NAME=value]")
            print("Set TRAIN_PRECISION=fp8 to select Megatron-SWIFT.")
            print("FineART settings (environment or CLI):")
            print(*(f"  {name}" for name in sorted(SETTINGS)), sep="\n")
            raise SystemExit(0)
        if argument == "--dry-run":
            dry_run = True
            continue
        option, equals, value = argument.partition("=")
        name = option.removeprefix("--")
        if name not in SETTINGS:
            swift_args.append(argument)
            continue
        if not equals:
            value = next(remaining, None)
            if value is None or value.startswith("--"):
                fail(f"Missing value for {name}", 2)
        env[name] = value
    return dry_run, swift_args


def require_file(path, description="file"):
    if not path.is_file() or path.stat().st_size == 0:
        fail(f"Missing or empty {description}: {path}")
    return path.resolve()


def comma_values(value):
    return [item for part in value.split(",") if (item := part.strip())]


def resolve_dataset_paths(sources):
    resolved = []
    for source in sources:
        name, separator, count = source.partition("#")
        path = Path(name)
        resolved.append(f"{path.resolve()}{separator}{count}" if path.is_file() else source)
    return resolved


def dataset_arguments(env, root):
    train_sources = comma_values(env.get("TRAIN_DATASETS", ""))
    val_sources = comma_values(env.get("VAL_DATASETS", ""))

    if env.get("TRAIN_JSONL") or env.get("VAL_JSONL"):
        if train_sources or val_sources:
            fail("Use TRAIN_DATASETS and VAL_DATASETS in place of TRAIN_JSONL and VAL_JSONL for a dataset mix.", 2)
        for name in ("TRAIN_JSONL", "VAL_JSONL"):
            if not env.get(name):
                fail(f"Set {name} when using prepared Swift JSONL")
        train = require_file(Path(env["TRAIN_JSONL"]))
        val = require_file(Path(env["VAL_JSONL"]))
        if train.samefile(val):
            fail("TRAIN_JSONL and VAL_JSONL must be separate splits.", 2)
        train_sources, val_sources = [str(train)], [str(val)]

    train_sources = resolve_dataset_paths(train_sources or ["fineart_train"])
    val_sources = resolve_dataset_paths(val_sources or ["fineart_val"])
    source_names = {source.split("#", 1)[0] for source in train_sources + val_sources}
    data_root = Path(env["WM_DATA_ROOT"])
    plugins = []
    if source_names & {"fineart_train", "fineart_val"}:
        default_groups = data_root / "processed/llm_wm/fineart_file_groups_7"
        groups = Path(env.get("FINEART_GROUPS_DIR") or default_groups).resolve()
        require_file(groups / "groups.json", "FineART group plan")
        env["FINEART_GROUPS_DIR"] = str(groups)
        for name, value in {
            "FINEART_TRAIN_SAMPLES": "0", "FINEART_VAL_SAMPLES": "128",
            "FINEART_REQUIRE_PROGRESS": "false", "FINEART_POSITION_UNIT": "cm",
        }.items():
            env[name] = env.get(name) or value
        plugins.append(str(root / "dataset/swift_fineart.py"))
    if "honey_vqa" in source_names:
        env["HONEY_DATA_ROOT"] = str(Path(env.get("HONEY_DATA_ROOT") or
                                         data_root / "HoneyDataV2/Honey-Data-V2").resolve())
        plugins.append(str(root / "dataset/swift_honeydata.py"))
    prepared = sorted(name for name in source_names if Path(name).suffix.lower() in {".jsonl", ".parquet"}
                      and Path(name).is_file())
    if prepared:
        env["WM_SWIFT_PREPARED_FILES"] = json.dumps(prepared)
        plugins.append(str(root / "dataset/swift_prepared.py"))
    return ["--dataset", *train_sources, "--val_dataset", *val_sources], plugins


def swift_runtime(env, root, model_type):
    swift_dir = Path(env["SWIFT_DIR"]).resolve()
    if model_type == "qwen4_moe":
        code = Path(env["WM_AG_DATA"]) / "code"
        if swift_dir == (code / "ms-swift").resolve():
            swift_dir = (code / "ms-swift-qwen4").resolve()
            env["WM_SWIFT_OVERLAY"] = env.get("WM_SWIFT_OVERLAY") or str(
                Path(env["WM_RUNTIME"]) / "overlays/swift-qwen4")
        # Qwen4's tokenizer uses XGrammar without the optional PyTorch DLPack extension.
        env["TVM_FFI_DISABLE_TORCH_C_DLPACK"] = env.get("TVM_FFI_DISABLE_TORCH_C_DLPACK") or "1"

    if not (swift_dir / "swift").is_dir():
        fail(f"Swift source checkout not found: {swift_dir}")
    python_paths = [str(swift_dir)]
    if env.get("WM_SWIFT_OVERLAY"):
        overlay = Path(env["WM_SWIFT_OVERLAY"]).resolve()
        if not overlay.is_dir():
            fail(f"Swift dependency overlay not found: {overlay}")
        env["WM_SWIFT_OVERLAY"] = str(overlay)
        python_paths.append(str(overlay))
    python_paths.append(str(root))
    python_paths.extend(env.get("PYTHONPATH", "").split(os.pathsep))
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(path for path in python_paths if path))
    env["SWIFT_DIR"] = str(swift_dir)
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS") or "8"
    env["IMAGE_MAX_TOKEN_NUM"] = env.get("IMAGE_MAX_TOKEN_NUM") or "512"
    return swift_dir


def precision_arguments(env, backend, precision):
    if not precision:
        return []
    if precision == "fp8":
        if backend != "megatron":
            fail("FP8 training requires TRAIN_BACKEND=megatron.", 2)
        return ["--fp8_format", env.get("FP8_FORMAT") or "hybrid",
                "--fp8_recipe", env.get("FP8_RECIPE") or "delayed"]
    if precision not in {"bf16", "fp16"}:
        fail("TRAIN_PRECISION must be bf16, fp16, or fp8.", 2)
    bf16 = precision == "bf16"
    args = ["--torch_dtype", "bfloat16" if bf16 else "float16"]
    if backend == "megatron":
        args.extend(["--bf16", "true" if bf16 else "false", "--fp16", "false" if bf16 else "true"])
    return args


def build_launch(env, swift_args):
    root = Path(env["WM_ROOT"]).resolve()
    if not env.get("MODEL_DIR"):
        fail("Set MODEL_DIR to a local model directory")
    model = Path(env["MODEL_DIR"]).resolve()
    config_file = require_file(model / "config.json", "model config")
    try:
        model_config = json.loads(config_file.read_text())
    except json.JSONDecodeError as error:
        fail(f"Invalid model config {config_file}: {error.msg}")
    if not isinstance(model_config, dict):
        fail(f"Expected a JSON object in model config {config_file}")
    swift_dir = swift_runtime(env, root, model_config.get("model_type"))

    fp8_settings = env.get("FP8_FORMAT") or env.get("FP8_RECIPE")
    precision = env.get("TRAIN_PRECISION") or ("fp8" if fp8_settings else "")
    if fp8_settings and precision != "fp8":
        fail("FP8_FORMAT and FP8_RECIPE require TRAIN_PRECISION=fp8.", 2)
    backend = env.get("TRAIN_BACKEND") or ("megatron" if precision == "fp8" else "swift")
    if backend not in BACKENDS:
        fail("TRAIN_BACKEND must be swift or megatron.", 2)
    module, recipe = BACKENDS[backend]
    config = require_file(Path(env.get("TRAIN_CONFIG") or root / "configs/training" / recipe), "training config")
    precision_args = precision_arguments(env, backend, precision)

    platform_launch = env.get("WM_PLATFORM_LAUNCH") == "1"
    save_dir = env.get("SAVE_DIR") or (None if platform_launch else env.get("OUTPUT_DIR"))
    nodes = env.get("NNODES") or "1"
    if not re.fullmatch(r"[1-9][0-9]*", nodes):
        fail("NNODES must be a positive integer.", 2)
    if int(nodes) > 1 and not save_dir:
        fail("Set SAVE_DIR to the same shared directory on every node.", 2)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = Path(save_dir or Path(env["WM_RUNTIME"]) / "outputs" / f"fineart-{timestamp}").resolve()

    data_args, plugins = dataset_arguments(env, root)
    args = ["sft", str(config), "--model", str(model), *data_args,
            "--split_dataset_ratio", "0", "--output_dir", str(output)]
    swift_flags = {argument.split("=", 1)[0] for argument in swift_args}
    duration_flags = {"--train_iters", "--train-iters", "--num_train_epochs", "--num-train-epochs"}
    # Megatron derives the step limit from epochs when both are set.
    if (config == root / "configs/training/fineart_megatron.yaml"
            and not (env.get("MAX_STEPS") or env.get("NUM_TRAIN_EPOCHS") or swift_flags & duration_flags)):
        args.extend(["--num_train_epochs", "1"])

    loss_weight = env.get("NUM_LOSS_WEIGHT")
    if loss_weight and not re.fullmatch(r"0+(?:\.0+)?", loss_weight):
        if backend != "swift":
            fail("NUM_LOSS_WEIGHT requires TRAIN_BACKEND=swift.", 2)
        if (env.get("LOSS_TYPE") or "fineart_num_loss") != "fineart_num_loss":
            fail("NUM_LOSS_WEIGHT conflicts with LOSS_TYPE.", 2)
        env["LOSS_TYPE"] = "fineart_num_loss"
        plugins.append(str(root / "loss/fineart_num_loss.py"))
    if plugins:
        args.extend(["--external_plugins", *plugins])

    for name, (swift_flag, megatron_flag) in OVERRIDES.items():
        if value := env.get(name):
            flag = megatron_flag if backend == "megatron" else swift_flag
            if flag is None:
                fail(f"{name} is not supported by TRAIN_BACKEND={backend}.", 2)
            values = comma_values(value) if name in {"LOG_BACKEND", "INTERLEAVE_PROB"} else [value]
            if values:
                args.extend([f"--{flag}", *values])
    # Swift passes these through its callback arguments. The SDK also reads these names from the environment.
    env.pop("SWANLAB_PROJECT", None)
    env.pop("SWANLAB_EXP_NAME", None)
    if backend == "swift":
        fp8_flags = swift_flags & {"--fp8", "--fp8_format", "--fp8_recipe", "--fp8_param_gather"}
        if fp8_flags:
            fail(f"{min(fp8_flags)} requires TRAIN_BACKEND=megatron.", 2)
    args.extend(precision_args)
    if platform_launch:
        args.extend(["--ignore_args_error", "true"])
    return swift_dir, backend, [sys.executable, "-m", module, *args, *swift_args]


def main():
    env = os.environ.copy()
    dry_run, swift_args = read_options(sys.argv[1:], env)
    swift_dir, backend, command = build_launch(env, swift_args)
    if dry_run:
        print(shlex.join(command))
        return
    if backend == "megatron":
        check = Path(env["WM_ROOT"]) / "scripts/check_swift_fp8.py"
        result = subprocess.run([sys.executable, str(check)], env=env)
        if result.returncode:
            raise SystemExit(result.returncode)
    os.chdir(swift_dir)
    os.execve(command[0], command, env)


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    main()
