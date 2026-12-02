"""环境自检：请在有 GPU 的服务器上运行，确认依赖与 CUDA 可用。"""

from __future__ import annotations

import importlib
import platform
import sys


REQUIRED = [
    "torch",
    "transformers",
    "accelerate",
    "peft",
    "bitsandbytes",
    "datasets",
    "huggingface_hub",
    "numpy",
    "scipy",
    "pandas",
    "sklearn",
    "statsmodels",
    "tqdm",
    "matplotlib",
]


def main() -> None:
    print(f"Python: {platform.python_version()}")
    print(f"Executable: {sys.executable}")

    for name in REQUIRED:
        module = importlib.import_module(name)
        print(f"  {name:16s} {getattr(module, '__version__', 'unknown')}")

    import torch

    print(f"\nCUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA runtime: {torch.version.cuda}")
        print(f"Device count: {torch.cuda.device_count()}")
        for index in range(torch.cuda.device_count()):
            capability = torch.cuda.get_device_capability(index)
            print(
                f"  cuda:{index}  {torch.cuda.get_device_name(index)}  "
                f"compute capability={capability}"
            )
        print(f"bfloat16 supported: {torch.cuda.is_bf16_supported()}")
    else:
        print("!! 未检测到可用 GPU —— 本脚本应在服务器上运行，而非本机。")

    from transformers import BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    print(f"\n4-bit 配置: {bnb_config.to_dict()}")


if __name__ == "__main__":
    main()
