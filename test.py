import method
import isheach
import numpy as np
import torch
import os
import data_read
import time

if __name__ == "__main__":
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"检测到 {gpu_count} 个 GPU:")

        for i in range(gpu_count):
            # 获取 GPU 名称
            gpu_name = torch.cuda.get_device_name(i)
            # 获取显存信息
            total_mem = torch.cuda.get_device_properties(i).total_memory / 1024 ** 3
            print(f"GPU {i}: {gpu_name}, 显存: {total_mem:.2f} GB")
    else:
        print("没有可用的 CUDA GPU")
    current_path = os.path.dirname(__file__)
    data_feature, data_lab = data_read.get_data_csv("KDDCup99_withoutdupl_norm.csv")
    data_num = data_feature.shape[0]
    abnormal = np.sum(data_lab)
    con = abnormal / data_num
    data_feature = torch.tensor(data_feature, dtype=torch.float32, device='cuda')
    data_feature = (data_feature - torch.mean(data_feature)) / torch.std(data_feature)
    scores_list = np.zeros((2, data_num))
    clf = method.NewMethod6(n_neighbors=2, alpha=0.7, beta=2, device='cuda')
    start = time.time()
    cls = clf.fit(data_feature)
    end = time.time()
    print(end-start)
