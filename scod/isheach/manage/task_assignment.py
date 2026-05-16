import os
import shutil
import time
import pandas as pd
import torch
from .generate_function import generate_parameter_combinations
import pickle
import math
import re
import sys
from pathlib import Path


class TaskManager:
    def __init__(self, current_path):
        self.task_list = None
        self.task_main_manager = None
        self.task_has_assigned = None
        self.task_address = None
        self.current_path = current_path
        self.info_show = False
        self.cpu_num = os.cpu_count()
        self.cpu_address = None
        self.cuda_address = None
        self.runner_address = None
        self.process_task = True
        self.cpu_task = None
        self.gpu_task = None
        self.priority_sequence = None
        self.summary_address = None
        self.task_des_len = None
        self.cpu_task_max_len = 128 * 64
        self.gpu_task_max_len = 1024
        self.cpu_task_num = 100
        self.gpu_task_num = 100
        self.runner_index = None
        self.device = 'cpu'
        self.sleep_time = 10

    def check_task_status(self):
        pass

    def sleep_time_set(self, in_data):
        self.sleep_time = in_data

    # 打开详细信息
    def info_show_open(self):
        self.info_show = True

    # 关闭详细信息
    def info_show_close(self):
        self.info_show = False

    def modify_cpu_task_max_len(self, _input):
        self.cpu_task_max_len = _input

    def modify_gpu_task_max_len(self, _input):
        self.gpu_task_max_len = _input

    def modify_cpu_task_num(self, _input):
        self.cpu_task_num = _input

    def modify_gpu_task_num(self, _input):
        self.gpu_task_num = _input

    # 任务地址初始化
    def initial_task_address(self, task_address):
        self.task_address = os.path.join(self.current_path, task_address)
        if os.path.exists(self.task_address):
            if self.info_show:
                print(f'已经存在指定的任务地址 {self.task_address}.')
        else:
            if self.info_show:
                print(f'由于不存在当前指定的任务地址，正在尝试创建当前指定的任务地址.')
            parent_address = self.remove_last_path_component_robust(self.task_address)
            if os.path.exists(parent_address):
                os.makedirs(self.task_address)
                if self.info_show:
                    print(f'创建文件夹成功...')
            else:
                print(f'指定文件夹不存在，且无法创建对应的文件夹，请检查地址{self.task_address}之后重试.')

        self.cpu_address = os.path.join(self.task_address, 'cpu')
        self.cuda_address = os.path.join(self.task_address, 'gpu')
        self.runner_address = os.path.join(self.task_address, 'runner')
        self.summary_address = os.path.join(self.task_address, 'summary')

        if os.path.exists(self.cpu_address):
            self.task_main_manager = False
            if self.info_show:
                print(f'当前进程不是主要的任务管理进程.')
        else:
            self.task_main_manager = True
            if self.info_show:
                print(f'当前进程是主要的任务管理进程.')

            os.makedirs(self.cpu_address)
            if self.info_show:
                print(f'完成创建cpu文件夹.')

            os.makedirs(self.cuda_address)
            if self.info_show:
                print(f'完成创建gpu文件夹.')

            os.makedirs(self.runner_address)
            if self.info_show:
                print(f'完成创建runner文件夹.')

            os.makedirs(self.summary_address)
            if self.info_show:
                print(f'完成创建summary文件夹.')

    # 任务的计算和分配
    def assign_task(self, task_list, priority_sequence):
        # 区分cpu任务和gpu任务
        self.cpu_task = list()
        self.gpu_task = list()
        self.task_des_len = len(task_list[0]) - 1

        for simple_task in task_list:
            if simple_task[0] == 'cpu':
                self.cpu_task.extend(generate_parameter_combinations(*simple_task[1:]))
            elif simple_task[0] == 'cuda' or simple_task[0] == 'gpu':
                self.gpu_task.extend(generate_parameter_combinations(*simple_task[1:]))
            else:
                print(f'{simple_task}因为无法识别指定的运算器，所以没有生成任务.')

        # 检查是否有已经完成的任务
        complete_task = self.check_complete_task()
        if complete_task:
            complete_task = set(complete_task)
            self.cpu_task = list(set(self.cpu_task) - complete_task)
            self.gpu_task = list(set(self.gpu_task) - complete_task)
        else:
            try:
                self.cpu_task = list(set(self.cpu_task))
            except:
                self.cpu_task = self.cpu_task
            try:
                self.gpu_task = list(set(self.gpu_task))
            except:
                self.gpu_task = self.gpu_task

        # 任务排序，让使用相同数据集的任务可以在一起，减少io消耗
        self.priority_sequence = priority_sequence
        self.cpu_task = self.multi_level_sort(self.cpu_task, self.priority_sequence)
        if self.info_show:
            print(f'cpu任务有{len(self.cpu_task)}个...')
        self.gpu_task = self.multi_level_sort(self.gpu_task, self.priority_sequence)
        if self.info_show:
            print(f'gpu任务有{len(self.gpu_task)}个...')

        # 将部分任务划分后，写入对应的任务存储的地方：
        if len(self.cpu_task) != 0:
            self.cpu_task = self.split_and_save_tuples(self.cpu_task, self.cpu_task_num, self.cpu_task_max_len, self.cpu_address)
            if len(self.cpu_task) != 0:
                filename = os.path.join(self.summary_address, "cpu_remaining.pkl")
                with open(filename, 'wb') as f:
                    pickle.dump(self.cpu_task, f)
        if len(self.gpu_task) != 0:
            self.gpu_task = self.split_and_save_tuples(self.gpu_task, self.gpu_task_num, self.gpu_task_max_len, self.cuda_address)
            if len(self.gpu_task) != 0:
                filename = os.path.join(self.summary_address, "gpu_remaining.pkl")
                with open(filename, 'wb') as f:
                    pickle.dump(self.gpu_task, f)

    # 执行函数
    def fit(self, method):
        # 创建自己的处理文件夹
        self.runner_index = str(self.create_smallest_missing_number_directory(self.runner_address))
        task_address = os.path.join(self.runner_address, self.runner_index)
        processed_address = os.path.join(self.summary_address, self.runner_index)
        os.makedirs(processed_address)
        if self.device == 'cpu':
            if self.info_show:
                print(f'设置使用cpu处理cpu任务.')
            address = self.cpu_address
        else:
            if self.info_show:
                print(f'设置使用cuda处理gpu任务.')
            address = self.cuda_address


        while 1:
            task_file = os.listdir(address)
            if len(task_file) == 0:
                os.rmdir(task_address)
                break
            source = os.path.join(address, task_file[0])
            shutil.move(source, task_address)
            task_table = self.load_package(os.path.join(task_address, task_file[0]))
            method(task_table, os.path.join(self.runner_address, self.runner_index))
            self.move_file_with_rename(os.path.join(task_address, 'result.csv'), processed_address)
            os.remove(os.path.join(task_address, task_file[0]))

    @staticmethod
    def move_file_with_rename(src_file, dest_dir):
        """
        移动文件到目标目录，如果存在同名文件则自动重命名

        参数:
            src_file: 源文件路径
            dest_dir: 目标目录路径

        返回:
            新文件的完整路径
        """
        # 确保目标目录存在
        os.makedirs(dest_dir, exist_ok=True)

        # 获取文件名和扩展名
        src_path = Path(src_file)
        dest_dir_path = Path(dest_dir)
        filename = src_path.name
        stem = src_path.stem  # 文件名不含扩展名
        suffix = src_path.suffix  # 扩展名

        # 构建目标文件路径
        dest_file = dest_dir_path / filename

        # 如果目标文件不存在，直接移动
        if not dest_file.exists():
            shutil.move(src_file, dest_file)
            return str(dest_file)

        # 如果存在同名文件，添加数字后缀直到找到不重复的名称
        counter = 1
        while True:
            new_filename = f"{stem}_{counter}{suffix}"
            new_dest_file = dest_dir_path / new_filename

            if not new_dest_file.exists():
                shutil.move(src_file, new_dest_file)
                return str(new_dest_file)

            counter += 1



    @staticmethod
    def create_smallest_missing_number_directory(directory_path):
        # 获取目录中的所有条目
        try:
            entries = os.listdir(directory_path)
        except FileNotFoundError:
            print(f"错误：目录 '{directory_path}' 不存在。")
            sys.exit(1)
        except PermissionError:
            print(f"错误：没有权限访问目录 '{directory_path}'。")
            sys.exit(1)

        # 提取所有正整数文件夹名
        numbers = set()
        for entry in entries:
            entry_path = os.path.join(directory_path, entry)
            if os.path.isdir(entry_path):
                if entry.isdigit():
                    num = int(entry)
                    if num > 0:
                        numbers.add(num)

        # 找到最小的缺失正整数
        n = 1
        while n in numbers:
            n += 1

        # 创建新目录
        new_dir_name = str(n)
        new_dir_path = os.path.join(directory_path, new_dir_name)
        try:
            os.makedirs(new_dir_path)
            print(f"创建目录: {new_dir_path}")
        except OSError as e:
            print(f"错误：无法创建目录 '{new_dir_path}'。原因: {e}")
            sys.exit(1)

        return n

    # 排序代码
    @staticmethod
    def multi_level_sort(input_data, priority_sequence):
        def sort_key(t):
            return [t[i] for i in priority_sequence]

        return sorted(input_data, key=sort_key)

    # 读取summary中输出的数据, 并汇报哪些任务已经完成
    def check_complete_task(self):
        file_list = os.listdir(self.summary_address)

        if not file_list:
            return False
        else:
            process_task_list = list()
            for file in file_list:
                if len(file) >= 5 and file[-4:]:
                    df = pd.read_csv(os.path.join(self.summary_address, file))
                    df = df.iloc[:, :self.task_des_len]
                    tuple_list = [tuple(row) for row in df.values]
                    process_task_list.extend(tuple_list)
            return process_task_list

    # 划分并存储任务
    def split_and_save_tuples(self, tuple_list, n, m, output_dir):
        """
           将元组列表按照指定规则分包保存为pkl文件

           参数:
           tuple_list: 输入的元组列表
           n: 最多支持的分包数量
           m: 每个包中最多包含的元组数量
           output_dir: 输出目录

           返回:
           未被分配的剩余元组列表
           """

        total_tuples = len(tuple_list)

        # 如果n*m小于等于总元组数，则分配n*m个元组
        if n * m <= total_tuples:
            # 分配前n*m个元组
            allocated = tuple_list[:n * m]
            remaining = tuple_list[n * m:]

            # 分成n个包，每个包m个元组
            for i in range(n):
                start_idx = i * m
                end_idx = start_idx + m
                package = allocated[start_idx:end_idx]

                # 保存为pkl文件
                filename = os.path.join(output_dir, f"package_{i + 1}.pkl")
                with open(filename, 'wb') as f:
                    pickle.dump(package, f)
                if self.info_show:
                    print(f"已保存包 {i + 1}: {filename} (包含 {len(package)} 个元组)")

            return remaining

        # 如果n*m大于总元组数，则尽可能均分
        else:
            # 计算实际需要的包数
            k = min(n, math.ceil(total_tuples / m))

            # 计算每个包的基本大小和余数
            base_size = total_tuples // k
            remainder = total_tuples % k

            start_idx = 0
            for i in range(k):
                # 计算当前包的大小
                package_size = base_size + 1 if i < remainder else base_size

                # 提取当前包的元组
                end_idx = start_idx + package_size
                package = tuple_list[start_idx:end_idx]

                # 保存为pkl文件
                filename = os.path.join(output_dir, f"package_{i + 1}.pkl")
                with open(filename, 'wb') as f:
                    pickle.dump(package, f)
                print(f"已保存包 {i + 1}: {filename} (包含 {len(package)} 个元组)")

                # 更新起始索引
                start_idx = end_idx

            # 所有元组都已分配，返回空列表
            return []

    # 读取包的函数
    @staticmethod
    def load_package(filename: str):
        """
        从pkl文件加载包

        参数:
        filename: pkl文件路径

        返回:
        包中的元组列表
        """
        with open(filename, 'rb') as f:
            return pickle.load(f)

    @staticmethod
    def remove_last_path_component_robust(path):
        """
        更健壮的去除路径最后一级的函数

        参数:
            path (str): 输入的路径，可以是文件或文件夹路径

        返回:
            str: 去除最后一级后的路径
        """
        # 处理空路径
        if not path or path.isspace():
            return path

        # 规范化路径
        normalized_path = os.path.normpath(path)

        # 处理根目录情况
        if normalized_path in ('/', '\\') or (
                len(normalized_path) == 3 and normalized_path[1:3] == ':\\'):  # Windows根目录如 C:\
            return normalized_path

        # 处理当前目录和上级目录的特殊情况
        if normalized_path in ('.', '..'):
            return normalized_path

        # 分割路径并返回父目录
        parent_dir = os.path.dirname(normalized_path)

        # 如果父目录为空，说明已经是顶级目录
        if not parent_dir:
            # 对于相对路径如 "file.txt"，返回当前目录 "."
            return "."

        return parent_dir

    @staticmethod
    def find_missing_numbered_files(directory_path, max_number):
        """
        检查目录中的文件数量是否少于给定最大值，
        如果是，则返回小于该最大值的所有缺失正整数编号

        参数:
        directory_path (str): 要检查的目录路径
        max_number (int): 最大编号值

        返回:
        list: 缺失的数字列表，如果文件数量不少于最大值则返回空列表
        """
        # 验证输入
        # 获取目录中的所有文件（不包括子目录）
        try:
            files = [f for f in os.listdir(directory_path)
                     if os.path.isfile(os.path.join(directory_path, f))]
        except PermissionError:
            print(f"错误：没有权限访问目录 '{directory_path}'")
            sys.exit(1)

        # 检查文件数量是否少于最大值
        if len(files) >= max_number:
            return []  # 文件数量不少于最大值，返回空列表

        # 提取所有有效的数字（正整数）
        existing_numbers = set()
        for file in files:
            # 移除文件扩展名
            filename_without_ext = os.path.splitext(file)[0]
            filename_without_ext = filename_without_ext.split('_')[-1]

            # 检查文件名是否为数字
            if filename_without_ext.isdigit():
                num = int(filename_without_ext)
                if num > 0 and num <= max_number:
                    existing_numbers.add(num)

        # 找出所有缺失的数字
        missing_numbers = []
        for i in range(1, max_number + 1):  # 包括最大值本身
            if i not in existing_numbers:
                missing_numbers.append(i)

        return missing_numbers

    def check_mode(self):
        while 1:
            if os.path.exists(os.path.join(self.summary_address, 'cpu_remaining.pkl')):
                self.cpu_task = self.load_package(os.path.join(self.summary_address, 'cpu_remaining.pkl'))
            else:
                self.cpu_task = list()

            if os.path.exists(os.path.join(self.summary_address, 'gpu_remaining.pkl')):
                self.gpu_task = self.load_package(os.path.join(self.summary_address, 'gpu_remaining.pkl'))
            else:
                self.gpu_task = list()

            if len(self.cpu_task) == 0 and len(self.gpu_task) == 0 and len(os.listdir(self.runner_address)) == 0 :
                if len(os.listdir(self.cuda_address)) == 0 and len(os.listdir(self.cpu_address)) == 0:
                    break

            if len(self.cpu_task) != 0:
                cpu_missing_list = self.find_missing_numbered_files(self.cpu_address, self.cpu_task_num)
                for num in cpu_missing_list:
                    if len(self.cpu_task) >= self.cpu_task_max_len:
                        package = self.cpu_task[:self.cpu_task_max_len]
                        self.cpu_task = self.cpu_task[self.cpu_task_max_len:]
                    elif len(self.cpu_task) == 0:
                        break
                    else:
                        package = self.cpu_task
                        self.cpu_task = list()
                    filename = os.path.join(self.cpu_address, f"package_{num}.pkl")
                    with open(filename, 'wb') as f:
                        pickle.dump(package, f)

            if len(self.gpu_task) != 0:
                gpu_missing_list = self.find_missing_numbered_files(self.cuda_address, self.gpu_task_num)
                for num in gpu_missing_list:
                    if len(self.gpu_task) >= self.gpu_task_max_len:
                        package = self.gpu_task[:self.gpu_task_max_len]
                        self.gpu_task = self.gpu_task[self.gpu_task_max_len:]
                    elif len(self.gpu_task) == 0:
                        break
                    else:
                        package = self.gpu_task
                        self.gpu_task = list()
                    filename = os.path.join(self.cuda_address, f"package_{num}.pkl")
                    with open(filename, 'wb') as f:
                        pickle.dump(package, f)

            filename = os.path.join(self.summary_address, 'cpu_remaining.pkl')
            if len(self.cpu_task) > 0:
                with open(filename, 'wb') as f:
                    pickle.dump(self.cpu_task, f)
            else:
                if os.path.exists(filename):
                    os.remove(filename)

            filename = os.path.join(self.summary_address, 'gpu_remaining.pkl')
            if len(self.gpu_task) > 0:
                with open(filename, 'wb') as f:
                    pickle.dump(self.gpu_task, f)
            else:
                if os.path.exists(filename):
                    os.remove(filename)

            files = self.get_directory_names(self.summary_address)
            for file in files:
                file = os.path.join(self.summary_address, file)
                in_files = os.listdir(file)
                if len(in_files) > 0:
                    if os.path.exists(os.path.join(self.summary_address, 'result.csv')):
                        for in_file in in_files:
                            pd.read_csv(os.path.join(file, in_file)).to_csv(os.path.join(self.summary_address, 'result.csv'), mode='a', index=False, header=False)
                            os.remove(os.path.join(file, in_file))
                    else:
                        flag = 0
                        for in_file in in_files:
                            if flag == 0:
                                pd.read_csv(os.path.join(file, in_file)).to_csv(os.path.join(self.summary_address, 'result.csv'), index=False)
                                flag += 1
                                os.remove(os.path.join(file, in_file))
                            else:
                                pd.read_csv(os.path.join(file, in_file)).to_csv(os.path.join(self.summary_address, 'result.csv'), mode='a', index=False, header=False)
                                os.remove(os.path.join(file, in_file))
            time.sleep(self.sleep_time)

    @staticmethod
    def get_directory_names(path):
        """获取指定路径下的所有文件夹名称（不包含完整路径）"""
        try:
            return [d for d in os.listdir(path)
                    if os.path.isdir(os.path.join(path, d))]
        except (PermissionError, FileNotFoundError) as e:
            print(f"错误: {e}")
            return []
                











