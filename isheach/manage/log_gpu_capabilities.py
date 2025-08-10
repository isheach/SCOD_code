import torch


def log_gpu_capabilities(verbose: bool = True) -> bool:
    """
    检测并记录系统的GPU能力信息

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
        else:
            print("⚠️  未检测到可用的 CUDA GPU 设备")

    return cuda_available


# 使用示例
if __name__ == "__main__":
    has_cuda = log_gpu_capabilities()

    if has_cuda:
        # 设置默认设备
        current_device = torch.cuda.current_device()
        print(f"\n当前使用的 GPU 设备: {torch.cuda.get_device_name(current_device)}")
