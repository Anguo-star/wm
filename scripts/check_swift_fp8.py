#!/usr/bin/env python3
"""Check the Megatron-SWIFT runtime and optionally exercise FP8 on a GPU."""

import argparse
from importlib import import_module
from importlib.metadata import version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Run FP8 forward and backward")
    args = parser.parse_args()

    # Import Swift's Megatron integration before opening the model or dataset.
    for module in ("swift.megatron", "megatron.core", "mcore_bridge", "transformer_engine.pytorch"):
        try:
            import_module(module)
        except (ImportError, OSError, RuntimeError) as error:
            raise SystemExit(f"Megatron runtime cannot import {module}: {error}") from error

    for package in ("torch", "megatron-core", "mcore-bridge", "transformer-engine"):
        print(f"{package} {version(package)}")

    if args.gpu:
        import torch
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import DelayedScaling, Format

        layer = te.Linear(64, 64, device="cuda", params_dtype=torch.bfloat16)
        inputs = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        with te.autocast(enabled=True, recipe=DelayedScaling(fp8_format=Format.HYBRID)):
            loss = layer(inputs).float().square().mean()
        loss.backward()
        weight_grad = layer.weight.grad
        if weight_grad is None or not torch.isfinite(weight_grad).all().item():
            raise RuntimeError("FP8 backward did not produce finite weight gradients")
        print(f"FP8 forward and backward passed on {torch.cuda.get_device_name()}")


if __name__ == "__main__":
    main()
