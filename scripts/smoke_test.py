"""4-bit 推理冒烟测试：请在服务器 GPU 上运行，验证量化加载与显存占用。

用法:
    python scripts/smoke_test.py --model Qwen/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--prompt", default="1+1等于几？只回答数字。")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA GPU，请在服务器上运行本脚本。")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quantization_config,
        device_map="auto",
    )

    inputs = tokenizer(args.prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )

    print("\n--- 模型输出 ---")
    print(tokenizer.decode(output[0], skip_special_tokens=True))
    print(
        f"\nPeak GPU memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB"
    )


if __name__ == "__main__":
    main()
