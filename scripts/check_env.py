"""Print what the training stack can see. Run: uv run python scripts/check_env.py

Every number in this project depends on library versions and hardware, so this
output is saved alongside results.
"""

import importlib.metadata as md
import platform

import torch


def main() -> None:
    print(f"python        {platform.python_version()}")
    for pkg in ["torch", "transformers", "accelerate", "peft", "bitsandbytes", "trl", "datasets"]:
        print(f"{pkg:<13} {md.version(pkg)}")

    print(f"cuda build    {torch.version.cuda}")
    print(f"cuda usable   {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA device visible. Check the NVIDIA driver and WSL GPU support.")

    props = torch.cuda.get_device_properties(0)
    print(f"gpu           {props.name}")
    print(f"vram          {props.total_memory / 2**30:.1f} GiB")
    print(f"bf16          {torch.cuda.is_bf16_supported()}")

    # A real kernel launch, not just a device query: a 4096x4096 matmul in bf16.
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b = a @ a
    torch.cuda.synchronize()
    print(f"matmul ok     {tuple(b.shape)}")


if __name__ == "__main__":
    main()
