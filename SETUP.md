# 环境搭建说明

本机**无 GPU**，所有依赖安装与模型运行请在配有 RTX 4090 的服务器上进行。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| `requirements.txt` | Python 依赖清单（版本下限，实测后需锁定） |
| `setup_env.sh` | 服务器一键安装脚本（conda 或 venv + CUDA PyTorch） |
| `scripts/check_env.py` | 环境自检：依赖版本、CUDA、GPU、4-bit 配置 |
| `scripts/smoke_test.py` | 4-bit 模型加载与推理冒烟测试，输出显存占用 |
| `.gitignore` | 忽略缓存、环境、实验产物 |

## 服务器操作步骤

1. 把整个项目目录同步到服务器（含上述文件）。
2. 进入项目目录，按需设置 CUDA wheel 版本后执行：

   ```bash
   CUDA_TAG=cu121 bash setup_env.sh   # 可选：cu118 / cu124，按服务器 CUDA 版本
   ```

3. 如服务器使用 conda，激活环境：

   ```bash
   conda activate istruth
   ```

   若使用 venv：

   ```bash
   source .venv/bin/activate
   ```

4. 验证环境：

   ```bash
   python scripts/check_env.py
   ```

5. （可选）下载模型并做 4-bit 推理冒烟测试：

   ```bash
   python scripts/smoke_test.py --model Qwen/Qwen2.5-7B-Instruct
   ```

6. 实验跑通后锁定依赖版本：

   ```bash
   pip freeze > requirements.lock.txt
   ```

## 注意事项

- Llama-3.1-8B-Instruct 属于 gated 模型，需在服务器上先 `huggingface-cli login` 并接受许可协议。
- 硬件约束：单卡 RTX 4090（24GB）；必要时 4-bit 量化；不做全参数微调；提取隐藏状态时控制 batch size。
- 不要在无 GPU 的本机执行 `setup_env.sh`、`check_env.py` 或 `smoke_test.py`。
