import os
import matplotlib.pyplot as plt
import numpy as np
import isheach

if __name__ == "__main__":
    current_path = os.path.dirname(__file__)

    save_path = os.path.join(current_path, 'picture', 'explain_picture.png')

    # 固定随机输
    isheach.seeds.set_random_seeds()

    # 创建 2x2 子图网格
    fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(10, 8))

    






