import pandas as pd
import os


def data_get(file_path_in):
    data_dict = dict()
    for file in os.listdir(file_path_in):
        df = pd.read_excel(os.path.join(file_path_in, file), engine='openpyxl')
        original_columns = df.columns.tolist()
        original_data = df.to_dict()

        # 确定列结构
        n_cols = len(original_columns)
        param_count = n_cols - 6  # 参数列数量（前2列+4指标）

        # 提取列名
        dataset_col = original_columns[0]
        metric_cols = original_columns[2 + param_count:2 + param_count + 4]

        data_dict[file[:-5]] = dict()
        for dataset_index in range(len(original_data[dataset_col])):
            data_dict[file[:-5]][original_data[dataset_col][dataset_index]] = [original_data[metric_cols[0]][dataset_index], original_data[metric_cols[1]][dataset_index], original_data[metric_cols[2]][dataset_index], original_data[metric_cols[3]][dataset_index]]
        data_dict[file[:-5]]['method_name'] = df.iloc[0, 1]
    return data_dict


def data_print_out(data_in, algorithm_name_in, metric_in, exclude_data):
    if metric_in == 0:
        print("\\begin{table*}[!htbp]\n\\centering\n\\caption{AUROC of Different Algorithms Across Multiple Datasets(\%)}\n\\label{tab:resu;t1}\n\\begin{tabular}{l *{", end='')
    elif metric_in == 1:
        print(
            "\\begin{table*}[!htbp]\n\\centering\n\\caption{Average Precision of Different Algorithms Across Multiple Datasets(\%)}\n\\label{tab:resu;t2}\n\\begin{tabular}{l *{",
            end='')
    elif metric_in == 2:
        print(
            "\\begin{table*}[!htbp]\n\\centering\n\\caption{R-Precision of Different Algorithms Across Multiple Datasets(\%)}\n\\label{tab:resu;t3}\n\\begin{tabular}{l *{",
            end='')
    elif metric_in == 3:
        print(
            "\\begin{table*}[!htbp]\n\\centering\n\\caption{Max-F1 of Different Algorithms Across Multiple Datasets(\%)}\n\\label{tab:resu;t4}\n\\begin{tabular}{l *{",
            end='')
    algorithm_num = len(algorithm_name_in)
    print(algorithm_num, end='')
    print("}{S}}\n\\toprule$\\mathbf{Anomaly Rate}$ ", end='')
    for name in algorithm_name_in:
        print("& $\\mathbf{" + data_in[name]['method_name'] + "}$", end='')
    print("\\\\\n\\midrule")
    for data_set in data_in['LOF'].keys():
        if data_set in exclude_data:
            continue
        print("$\mathbf{" + data_set + "}$", end="")
        temp_list = list()
        for name in algorithm_name_in:
            if data_set in data_in[name].keys():
                temp_list.append(data_in[name][data_set][metric_in])
            else:
                temp_list.append(-1)
        max_index = argmax(temp_list)
        for i in range(len(temp_list)):
            if i in max_index:
                print(" & $\mathbf{" + str(temp_list[i]*100)[:5].ljust(5, '0') + "}$", end="")
            elif temp_list[i] == -1:
                print('& \\text{--}', end="")
            else:
                print("& ${" + str(temp_list[i]*100)[:5].ljust(5, '0') + "}$", end="")
        print("\\\\")
    print("\\bottomrule\n\\end{tabular}\n\\end{table*}")


def argmax(numbers):
    temp_list = list()
    for i in numbers:
        if i == -1:
            temp_list.append(-1)
        elif i == 0:
            temp_list.append(0)
        else:
            temp_list.append(float(str(i)[:5]))
    max_val = max(temp_list)
    max_indices = [i for i, num in enumerate(temp_list) if num == max_val]
    return max_indices


if __name__ == "__main__":
    # exclude_data = ["WPBC", "Hepatitis", "Lymphography"]
    exclude_data = ['method_name']
    current_path = os.path.dirname(__file__)
    file_path = os.path.join(current_path, "analyze_result")
    algorithm_name = ["LOF", "COF", "CBLOF", "COPOD", "ECOD", "PCA", "IForest", "KNN", "Kmeans", "SCODN", "SCOD"]

    all_data = data_get(file_path)
    data_print_out(all_data, algorithm_name, 3, exclude_data)


