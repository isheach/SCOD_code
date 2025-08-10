import pandas as pd
import numpy as np
import os
from tqdm import tqdm


def process_data(input_file, output_file):
    # 读取Excel文件
    if input_file[-4:] == ".csv":
        df = pd.read_csv(input_file)
    else:
        df = pd.read_excel(input_file, engine='openpyxl')
    original_columns = df.columns.tolist()
    original_data = df.to_dict()

    # 确定列结构
    n_cols = len(original_columns)
    param_count = n_cols - 7  # 参数列数量（前2列+4指标+1用时）

    # 提取列名
    dataset_col = original_columns[5]
    method_col = original_columns[6]
    param_cols = original_columns[7:7 + param_count] if param_count > 0 else []
    metric_cols = original_columns[0: 4]

    dict_dataset = dict()

    for data_index in range(len(original_data[dataset_col])):
        temp = list()
        for parameter_i in param_cols:
            temp.append(original_data[parameter_i][data_index])
        for metric_i in metric_cols:
            temp.append(original_data[metric_i][data_index])
        if find_dataset_name(original_data[dataset_col][data_index]) in dict_dataset:
            dict_dataset[find_dataset_name(original_data[dataset_col][data_index])].append(temp)
        else:
            dict_dataset[find_dataset_name(original_data[dataset_col][data_index])] = [temp]

    analyze_list = list()
    for data_name, data_parameter in dict_dataset.items():
        temp_dict = dict()
        for i in range(len(data_parameter)):
            if not data_parameter[i][:-4]:
                analyze_list.append([data_name, np.mean(np.array(data_parameter), axis=0)])
                break
            else:
                if tuple(data_parameter[i][:-4]) in temp_dict.keys():
                    temp_dict[tuple(data_parameter[i][:-4])].append(data_parameter[i][-4:])
                else:
                    temp_dict[tuple(data_parameter[i][:-4])] = [data_parameter[i][-4:]]
        temp_list = list()
        name_list = list()
        for _key, _value in temp_dict.items():
            if len(_value) == 1:
                temp_list.append(np.array(_value[0]))
            else:
                temp_list.append(np.mean(np.array(_value), axis=0))
            name_list.append(_key)

        if param_count > 0:
            max_index = np.argmax(np.array(temp_list)[:, 0])
            analyze_list.append([data_name, name_list[max_index], np.array(temp_list)[max_index]])

    final_dict = dict()
    final_dict["数据集"] = list()
    final_dict["方法"] = list()
    for i in range(param_count):
        final_dict["参数"+str(i+1)] = list()
    final_dict["AUROC"] = list()
    final_dict["Average Precision"] = list()
    final_dict["R-Precision"] = list()
    final_dict["Max-F1"] = list()

    for i in range(len(analyze_list)):
        final_dict["数据集"].append(analyze_list[i][0])
        final_dict["方法"].append(original_data[method_col][0])
        for j in range(param_count):
            final_dict["参数" + str(j + 1)].append(analyze_list[i][1][j])
        if param_count > 0:
            final_dict["AUROC"].append(analyze_list[i][2][0])
            final_dict["Average Precision"].append(analyze_list[i][2][1])
            final_dict["R-Precision"].append(analyze_list[i][2][2])
            final_dict["Max-F1"].append(analyze_list[i][2][3])
        else:
            final_dict["AUROC"].append(analyze_list[i][1][0])
            final_dict["Average Precision"].append(analyze_list[i][1][1])
            final_dict["R-Precision"].append(analyze_list[i][1][2])
            final_dict["Max-F1"].append(analyze_list[i][1][3])

    df = pd.DataFrame(final_dict)
    if output_file[-4:] == ".csv":
        df.to_excel(output_file[:-4]+".xlsx", index=False)
    else:
        df.to_excel(output_file, index=False)


def find_dataset_name(input_str):
    return input_str[:input_str.find("_")]


def find_version_num(input_str):
    temp = input_str[:input_str.rfind(".")]
    temp = temp[temp.rfind("_")+1:]
    if len(temp) == 2 or len(temp) == 3:
        try:
            return int(temp[1:])
        except Exception as e:
            return 0


if __name__ == "__main__":
    current_path = os.path.dirname(__file__)
    file_path = os.path.join(current_path, "result")
    output_path = os.path.join(current_path, "analyze_result")

    for file in tqdm(os.listdir(file_path)):
        process_data(os.path.join(file_path, file), os.path.join(output_path, file))
