import pandas
import os

import pandas as pd

if __name__ == "__main__":
    object_path = 'result\\SCOD.csv'
    save_path = 'result\\SCODN.xlsx'

    df = pd.read_csv(object_path)

    condition = (df.iloc[:, 7] == 15) & \
                (df.iloc[:, 8] == 0.8) & \
                (df.iloc[:, 9] == 3)

    df = df[condition]
    df.iloc[:, 6] = 'SCOD*'
    print(df.shape)

    df.to_excel(save_path, index=False)
