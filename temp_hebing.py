import os
import pandas as pd

if __name__ == "__main__":
    current_path = os.path.dirname(__file__)
    old_csv_path = os.path.join(current_path, 'result', 'SCOD.csv')
    task_path = os.path.join(current_path, 'runner_list')
    file_list = os.listdir(task_path)
    old_df = pd.read_csv(old_csv_path)
    for file in file_list:
        new_df = pd.read_csv(os.path.join(task_path, file, 'SCOD.csv'))

        condition = (new_df.iloc[:, 0] == -1) & \
                    (new_df.iloc[:, 1] == -1) & \
                    (new_df.iloc[:, 2] == -1) & \
                    (new_df.iloc[:, 3] == -1)

        new_df = new_df[~condition]

        old_df = pd.concat([old_df, new_df], ignore_index=True)
    print('数据合并完成')
    old_df.to_csv(old_csv_path, index=False)
