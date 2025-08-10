import arff
import numpy as np
import os
import pandas as pd


def get_data(data_name):
    current_dir = os.path.dirname(__file__)
    with open(os.path.join(current_dir, 'real', data_name), 'r', encoding='utf-8') as f:
        data = arff.load(f)
    dataset = np.array(data['data'])
    data_set = dataset[:, :-2].astype(float)
    indices = [i for i, val in enumerate(dataset[0])
               if isinstance(val, str) and ('yes' in val.lower() or 'no' in val.lower())]
    lab_set = dataset[:, indices[0]]
    lab_set = np.where(lab_set == 'yes', 1, np.where(lab_set == 'no', 0, lab_set)).astype(int)
    return data_set, lab_set


def get_data_csv(data_name):
    current_dir = os.path.dirname(__file__)
    df = pd.read_csv(os.path.join(current_dir, "real_csv", data_name), skiprows=1, header=None)
    dataset = np.array(df)
    data_set = dataset[:, :-2].astype(float)
    indices = [i for i, val in enumerate(dataset[0])
               if isinstance(val, str) and ('yes' in val.lower() or 'no' in val.lower())]
    lab_set = dataset[:, indices[0]]
    lab_set = np.where(lab_set == 'yes', 1, np.where(lab_set == 'no', 0, lab_set)).astype(int)
    return data_set, lab_set

def get_data_test(data_name):
    current_dir = os.path.dirname(__file__)
    df = pd.read_csv(os.path.join(current_dir, "real_test", data_name), skiprows=1, header=None)
    dataset = np.array(df)
    data_set = dataset[:, :-2].astype(float)
    indices = [i for i, val in enumerate(dataset[0])
               if isinstance(val, str) and ('yes' in val.lower() or 'no' in val.lower())]
    lab_set = dataset[:, indices[0]]
    lab_set = np.where(lab_set == 'yes', 1, np.where(lab_set == 'no', 0, lab_set)).astype(int)
    return data_set, lab_set

if __name__ == "__main__":
    aaa, bbb = get_data_csv("Annthyroid_withoutdupl_norm_05_v1.csv")
    ccc, ddd = get_data("Annthyroid_withoutdupl_norm_05_v1.arff")
    print(np.sum(np.abs(aaa - ccc)))
    print(np.sum(np.abs(bbb - ddd)))

