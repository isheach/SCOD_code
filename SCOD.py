import math
import isheach
import os
import pickle
import re
import shutil
import data_read
import numpy as np
import torch
import method
import time
import pandas as pd


def create_next_numbered_folder(target_dir):
    # 获取目标目录下所有条目（文件和文件夹）
    entries = os.listdir(target_dir)

    # 存储所有数字文件夹的编号
    numbers = []

    # 正则表达式匹配纯数字文件夹名
    pattern = re.compile(r'^\d+$')

    for entry in entries:
        entry_path = os.path.join(target_dir, entry)
        # 只处理文件夹且名称是纯数字
        if os.path.isdir(entry_path) and pattern.match(entry):
            try:
                num = int(entry)
                numbers.append(num)
            except ValueError:
                pass  # 忽略转换失败的情况

    # 计算下一个文件夹编号
    next_num = 1
    if numbers:
        max_num = max(numbers)
        next_num = max_num + 1

    # 创建新文件夹
    new_folder = os.path.join(target_dir, str(next_num))
    os.makedirs(new_folder, exist_ok=True)
    print(f"已创建文件夹: {new_folder}")
    return str(next_num)


if __name__ == '__main__':
    # 检测gpu状态
    has_cuda = isheach.manage.log_gpu_capabilities()
    if has_cuda:
        current_device = 'cuda'
    else:
        current_device = 'cpu'

    # 获取本文件的地址
    current_dir = os.path.dirname(__file__)
    files_path = os.path.join(current_dir, "real_csv")
    file_list = os.listdir(files_path)

    # 检查是否已经有存在的任务清单
    if os.path.exists(os.path.join(current_dir, 'task_list')):
        pass
    else:
        os.makedirs(os.path.join(current_dir, 'task_list'))
        parameters = file_list, ['SCOD'], [2, 70, 1], [0.7, 0.95, 0.01], [2, 10, 1]
        input_parameter = isheach.manage.generate_parameter_combinations(*parameters)

        if os.path.isfile(os.path.join(current_dir, 'result', 'SCOD.csv')):

            data = pd.read_csv(os.path.join(current_dir, 'result', 'SCOD.csv'))
            data = [tuple(i) for i in data.iloc[:, 5:].values.tolist()]
            undo_task = list(set(input_parameter) - set(data))
            del input_parameter, data
        else:
            undo_task = input_parameter
            del input_parameter

        # 将任务分解为100份
        total_items = len(undo_task)
        chunk_size = math.ceil(total_items / 100)

        for i in range(100):
            # 计算当前分块的的起止索引
            start = i * chunk_size
            end = min((i + 1) * chunk_size, total_items)

            if start >= total_items:
                break

            chunk = undo_task[start:end]

            # 保存分块到文件
            filename = os.path.join(current_dir, 'task_list', f"chunk_{i:03d}.pkl")
            with open(filename, 'wb') as f:
                pickle.dump(chunk, f)
    print('任务分配完成！')

    # 查看是否有运行者文件夹，如果没有则创建之
    if os.path.exists(os.path.join(current_dir, 'runner_list')):
        pass
    else:
        os.makedirs(os.path.join(current_dir, 'runner_list'))

    # 获取当前正在运行的文件夹位置
    runner_path = create_next_numbered_folder(os.path.join(current_dir, 'runner_list'))

    while len(os.listdir(os.path.join(current_dir, 'task_list'))) > 0:
        source = os.path.join(current_dir, 'task_list', os.listdir(os.path.join(current_dir, 'task_list'))[0])
        destination = os.path.join(current_dir, 'runner_list', runner_path, os.listdir(os.path.join(current_dir, 'task_list'))[0])
        shutil.move(source, destination)

        with open(destination, 'rb') as f:
            chunk_data = pickle.load(f)

        # 判断csv的保存文件是否存在
        save_csv_path = os.path.isfile(os.path.join(current_dir, 'runner_list', runner_path, 'SCOD.csv'))
        file_exists = save_csv_path
        if not file_exists:
            temp_list = ['AUROC', 'Average Precision', 'R-Precision', 'Max-F1',  '计算用时', '数据集', '方法', '参数1', '参数2', '参数3']
            pd.DataFrame(columns=temp_list).to_csv(os.path.join(current_dir, 'runner_list', runner_path, 'SCOD.csv'), index=False)

        for task in chunk_data:
            data_feature, data_lab = data_read.get_data_csv(task[0])
            data_num = data_feature.shape[0]
            abnormal = np.sum(data_lab)
            con = abnormal / data_num
            data_feature = torch.tensor(data_feature, dtype=torch.float32, device='cuda')
            data_feature = (data_feature - torch.mean(data_feature)) / torch.std(data_feature)
            scores_list = np.zeros((2, data_num))
            clf = method.NewMethod6(n_neighbors=task[2], alpha=task[3], beta=task[4], device='cuda')
            try:
                start = time.time()
                cls = clf.fit(data_feature)
                end = time.time()
                metrics = isheach.torch_fun.compute_metrics_vectorized(clf.get_score(), data_lab)
                temp_list = metrics[0].tolist()
                temp_list.extend([end-start])
                temp_list.extend(task)
            except Exception as e:
                temp_list = [-1, -1, -1, -1, -1]
                temp_list.extend(task)
            pd.DataFrame([temp_list]).to_csv(os.path.join(current_dir, 'runner_list', runner_path, 'SCOD.csv'), mode='a', header=False, index=False)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()  # 确保操作完成
