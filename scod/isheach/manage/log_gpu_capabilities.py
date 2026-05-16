import torch
import time
import math
import numpy as np
import random
import subprocess
import re


def log_gpu_capabilities(verbose: bool = True) -> bool:
    """
    检测并记录系统的GPU能力信息（跨平台版本）

    参数:
        verbose (bool): 是否打印详细信息（默认为True）

    返回:
        bool: 系统是否至少有一个可用的CUDA GPU
    """
    cuda_available = torch.cuda.is_available()

    if verbose:
        if cuda_available:
            device_count = torch.cuda.device_count()
            print(f"检测到 {device_count} 个 CUDA 兼容的 GPU 设备:")

            for device_idx in range(device_count):
                try:
                    # 获取设备属性
                    device_props = torch.cuda.get_device_properties(device_idx)

                    # 提取设备信息
                    device_name = device_props.name
                    total_vram = device_props.total_memory / (1024 ** 3)  # 转换为GB
                    compute_capability = f"{device_props.major}.{device_props.minor}"

                    # 打印设备信息
                    print(f"  - GPU {device_idx}: {device_name}")
                    print(f"    ├─ 显存容量: {total_vram:.2f} GB")
                    print(f"    ├─ 计算能力: {compute_capability}")
                    print(f"    └─ 多处理器数量: {device_props.multi_processor_count}")

                except RuntimeError as e:
                    print(f"⚠️  获取 GPU {device_idx} 信息时出错: {str(e)}")

                    # 尝试使用nvidia-smi获取基本信息
                    try:
                        # 在Linux上使用nvidia-smi获取GPU信息
                        result = subprocess.run(
                            ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)

                        if result.returncode == 0:
                            gpu_info = result.stdout.strip().split('\n')
                            if device_idx < len(gpu_info):
                                name, memory = gpu_info[device_idx].split(', ')
                                print(
                                    f"    (通过nvidia-smi获取) GPU {device_idx}: {name}, 显存: {int(memory) / 1024:.1f} GB")
                    except (subprocess.TimeoutExpired, subprocess.SubprocessError, FileNotFoundError) as e:
                        print(f"    ⚠️  无法通过nvidia-smi获取GPU信息: {str(e)}")
        else:
            print("⚠️  未检测到可用的 CUDA GPU 设备")

            # 尝试检查系统是否有NVIDIA GPU但PyTorch无法识别
            try:
                # 检查是否有nvidia-smi命令
                result = subprocess.run(['which', 'nvidia-smi'],
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5)

                if result.returncode == 0:
                    # 尝试运行nvidia-smi
                    result = subprocess.run(['nvidia-smi', '--query-gpu=count', '--format=csv,noheader,nounits'],
                                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)

                    if result.returncode == 0:
                        gpu_count = int(result.stdout.strip())
                        print(f"⚠️  系统检测到 {gpu_count} 个NVIDIA GPU，但PyTorch无法访问")
                        print("   可能原因:")
                        print("   1. PyTorch未安装CUDA版本")
                        print("   2. CUDA驱动版本与PyTorch不兼容")
                        print("   3. 权限问题（在某些Linux系统上需要特定权限访问GPU）")
            except (subprocess.TimeoutExpired, subprocess.SubprocessError, FileNotFoundError, ValueError):
                pass  # 忽略这些异常

    return cuda_available


# 测试函数
if __name__ == "__main__":
    log_gpu_capabilities(verbose=True)
