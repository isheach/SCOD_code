import pandas as pd
import os
from scipy.stats import wilcoxon
from scipy.stats import friedmanchisquare
import Orange
import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":
    exclude_data = ["WPBC", "Hepatitis", "Lymphography"]
    parameter_list = ["AUROC", "Average Precision", "R-Precision", "Max-F1"]

    current_path = os.path.dirname(__file__)
    file_path = os.path.join(current_path, "analyze_result")
    files = os.listdir(file_path)
    data_all = dict()
    for file_name in files:
        data = pd.read_excel(os.path.join(file_path, file_name))
        data_all[data.iloc[0, 1]] = [list(data['数据集']), list(data['AUROC']), list(data['Average Precision']), list(data['R-Precision']), list(data['Max-F1'])]

    intersection_list = list()
    flag = 0
    for data_key, data_value in data_all.items():
        if not intersection_list and flag == 0:
            intersection_list = data_value[0]
            flag += 1
        else:
            intersection_list = [x for x in intersection_list if x in data_value[0]]
    intersection_list = [x for x in intersection_list if x not in exclude_data]
    method_name = list()
    for data_key in data_all.keys():
        method_name.append(data_key)

    method_num = len(method_name)
    data_num = len(intersection_list)
    result_all = np.zeros((4, data_num, method_num))
    for i in range(len(method_name)):
        for j in range(len(intersection_list)):
            data_index = data_all[method_name[i]][0].index(intersection_list[j])
            for k in range(4):
                result_all[k, j, i] = data_all[method_name[i]][k+1][data_index]
    rank_indices = np.argsort(np.argsort(result_all, axis=2)[:, :, ::-1], axis=2)+1
    mean_rank = np.mean(rank_indices, axis=1)
    mean_result = np.mean(result_all, axis=1)

    aaa = np.argsort(mean_rank, axis=1)

    for i in range(4):
        avranks = list(mean_rank[i])
        CD = Orange.evaluation.scoring.compute_CD(avranks, data_num, alpha='0.05')
        # 先创建图形和坐标轴
        Orange.evaluation.scoring.graph_ranks(avranks, method_name, cd=CD, width=8, textspace=1.5, reverse=True)

        plt.text(x=0.10, y=0.23, s="Avg.Rank")

        if i == 1:
            temp_list = list()
            start = 0.925
            zho = 0.068
            for k in range(8):
                temp_list.append(start - k * zho)
            temp_list = temp_list[::-1] + temp_list[1:]
            for j in range(method_num):
                if j < method_num / 2 - 1:
                    plt.text(x=0.775, y=temp_list[j], s=str(mean_result[i, aaa[i, j]] * 100)[:5])
                elif j >= method_num / 2 - 1:
                    plt.text(x=0.175, y=temp_list[j], s=str(mean_result[i, aaa[i, j]] * 100)[:5])
        elif i == 0:
            temp_list = list()
            start = 0.932
            zho = 0.066
            for k in range(8):
                temp_list.append(start - k * zho)
            temp_list = temp_list[::-1] + temp_list[1:]
            for j in range(method_num):
                if j < method_num / 2 - 1:
                    plt.text(x=0.775, y=temp_list[j], s=str(mean_result[i, aaa[i, j]] * 100)[:5])
                elif j >= method_num / 2 - 1:
                    plt.text(x=0.175, y=temp_list[j], s=str(mean_result[i, aaa[i, j]] * 100)[:5])
        elif i == 2:
            temp_list = list()
            start = 0.92
            zho = 0.07
            for k in range(8):
                temp_list.append(start - k * zho)
            temp_list = temp_list[::-1] + temp_list[1:]
            for j in range(method_num):
                if j < method_num / 2 - 1:
                    plt.text(x=0.775, y=temp_list[j], s=str(mean_result[i, aaa[i, j]] * 100)[:5])
                elif j >= method_num / 2 - 1:
                    plt.text(x=0.175, y=temp_list[j], s=str(mean_result[i, aaa[i, j]] * 100)[:5])
        elif i == 3:
            temp_list = list()
            start = 0.93
            zho = 0.069
            for k in range(8):
                temp_list.append(start - k * zho)
            temp_list = temp_list[::-1] + temp_list[1:]
            for j in range(method_num):
                if j < method_num / 2 - 1:
                    plt.text(x=0.775, y=temp_list[j], s=str(mean_result[i, aaa[i, j]] * 100)[:5])
                elif j >= method_num / 2 - 1:
                    plt.text(x=0.175, y=temp_list[j], s=str(mean_result[i, aaa[i, j]] * 100)[:5])

        # 立即显示图形
        plt.savefig(os.path.join(current_path, "picture", parameter_list[i]+".png"))








