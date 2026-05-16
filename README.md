# MST_SCOD

基于最小生成树 + 树聚类的异常检测方法，配套提供常见 baseline（Pyod / R DDoutlier / ELKI Java）的对比实验。

## 项目结构

```
SCOD/
├── main.py                            # 主入口: 一次跑完所有方法 → 自动汇总分析
├── scod/                              # 主包
│   ├── methods.py                     # 算法实现 (MST_SCOD + 所有 baseline)
│   ├── data_io.py                     # 数据读取 (ARFF / CSV)
│   ├── analyze.py                     # 结果汇总分析
│   ├── isheach/                       # 并行任务管理 + 距离/MST/评估工具
│   │   ├── manage/                    # TaskManager, 参数组合生成, GPU 检测
│   │   ├── torch_fun/                 # 基于 PyTorch 的距离/MST/指标计算
│   │   └── common_used/               # 随机数种子等
│   └── runners/                       # 算法 + 参数网格 + 并行策略的封装
│       ├── registry.py                # MethodRunner 基类 + 注册表
│       ├── worker.py                  # 通用并行 worker
│       └── methods_config.py          # 所有方法的注册声明
├── binaries/                          # 放 ELKI jar 的目录 (仅用 Java baseline 时需要)
├── data/                              # 数据集 (csv/arff), 自己放进去, 不入 git
├── results/                           # 每个方法的明细结果, 自动生成
├── analyze/                           # 每个方法在每个数据集上的最佳参数表
├── summary.xlsx                       # 所有方法的横向对比总表
├── requirements.txt
└── README.md
```

## 与原始项目的区别

原项目里每个算法都有一份独立入口（`SCOD.py` / `MSCOD.py` / `SCOD_gpu.py` / `MSCOD_cpu.py` / `MSTSCOD_cpu.py` / `MSTSCOD_new_cpu.py`），跑实验的流程是：

1. 手动 `python SCOD.py` → 在 `runner_list/{id}/SCOD.csv` 生成结果
2. **手动**把这个 csv 挪到 `result/SCOD.csv`
3. 对每个方法重复 1-2
4. 最后跑 `data_analyze.py` 出汇总

整理后只需要：

```bash
python main.py
```

每个方法跑完直接写到 `results/{方法名}.csv`，跑完所有方法后自动调 `scod.analyze.aggregate_results` 出 `analyze/{方法名}.xlsx`，再用 `combine_into_single_table` 拼成 `summary.xlsx`。**全程不需要手动搬运任何中间文件。**

中途崩了也没关系——每个方法支持**断点续跑**：再次启动时会读已有的 csv，跳过已经做过的任务。

## 已经清理掉的部分

- 自研方法 `NewMethod5` / `NewMethod6` / `NewMethod7` / `NewMethod8`：效果不如 `NewMethod9` 或跑不出结果，已删除（`NewMethod9` 重命名为 `MST_SCOD` 保留）
- `MyLOF` / `MyCOF`：手写实现，已被 `PyodLOF` / `PyodCOF` 取代
- `PyodLOCI` / `PyodSOD` / `PyodROD` / `PyodOCSVM` / `PyNomalyloop`：最终实验中未使用，已删除
- 一系列 `test*.py` / `temp*.py` / `manage_*task.py`：临时调试脚本
- `mnist_test.py` / `time_cost_*.py` / `time_compare.py`：临时实验脚本
- `run.py`：来自 HySortOD 项目的对比基准代码，引用模块根本不存在
- 边缘检测 1.1 项目里独立的算法 `.py` 入口：已被新版本的 `methods.py` 整合
- `save_tensor_to_csv` 保留（Java baseline 需要它写中间 csv）

## 安装

### 必装依赖（跑自研方法 + Pyod baseline 所需）

```bash
pip install -r requirements.txt
```

### 可选：R baseline 依赖

要跑 `RLOCI` / `RINFLO` / `RNOF` 需要：

1. 本机装 R（4.0+ 推荐）
2. 在 R 里装 DDoutlier 包：
   ```R
   install.packages("DDoutlier")
   ```
3. Python 装 rpy2：
   ```bash
   pip install rpy2
   ```

不装的话，跑 R baseline 会抛 `RuntimeError`，**不影响其它方法运行**。

### 可选：Java baseline 依赖

要跑 `JavaKmeans` / `JavaKmeansMM` / `JavaEMOutlier` / `JavaSilhouette` 需要：

1. 本机有 `java` 命令（JDK 8+）
2. 把 ELKI 的 jar 文件放到 `scod/binaries/elki-0.8.0.jar`
   - 下载地址：<https://elki-project.github.io/releases/>
   - 用更新版本的话，把 jar 名字对应改一下 `methods.py` 中 `JavaKmeans.__init__` 里的 `jar_path`

不装的话，跑 Java baseline 会抛 `subprocess` / `FileNotFoundError`，**不影响其它方法运行**。

## 准备数据

把 [DAMI 异常检测 benchmark 数据集](http://www.dbs.ifi.lmu.de/research/outlier-evaluation/DAMI/) 的 CSV 文件放到 `data/`。

CSV 格式约定：
- 第一行是表头
- 最后两列依次是 `outlier`（值为 'yes' / 'no'）和 `id`
- 中间所有列是特征（数值型）

如果你的数据格式不一样，改 `scod/data_io.py` 里的 `_split_features_labels` 即可。

## 使用

```bash
# 跑全部方法
python main.py

# 列出所有可用方法
python main.py --list

# 只跑指定的几个方法
python main.py --methods MST_SCOD LOF KNN HBOS

# 不重跑, 只对已有结果做汇总分析
python main.py --analyze-only

# 自定义数据目录 / 结果目录
python main.py --data-dir /path/to/data --results-dir /path/to/results
```

## 注册的方法清单

下面 16 个方法与项目最终实验中的方法一一对应（图片里的 14 个结果 + 3 个 R baseline 扩展 - 重命名后的 Java baseline 与图片对应）：

### 自研

| 名称 | 类 | 设备 |
|---|---|---|
| `MST_SCOD` | `methods.MST_SCOD` | cpu |

### Python baseline（Pyod）

`LOF` / `COF` / `CBLOF` / `HBOS` / `KNN` / `ECOD` / `IForest` / `PCA` / `COPOD`

### R baseline（DDoutlier）

`RLOCI` / `RINFLO` / `RNOF`

### Java baseline（ELKI）

`Kmeans` / `KMeansMM` / `EMOutlier` / `Silhouette`

## 添加新方法

在 `scod/methods.py` 实现一个有 `fit(x)` 和 `get_score()` 接口的类，然后在 `scod/runners/methods_config.py` 里加一段：

```python
@register
class MyMethodRunner(MethodRunner):
    name = 'MyMethod'
    device = 'cpu'                  # 或 'cuda'
    use_spawn = False               # GPU 任务或 numba JIT 任务建议 True
    n_processes = None              # None=os.cpu_count(); 1=单进程
    param_grid = (
        ('n_neighbors', (5, 30, 5)),    # 数值范围: 从 5 到 30 步长 5
        ('alpha', [0.5, 0.7, 0.9]),     # 或离散列表
    )

    def build_clf(self, n_neighbors, alpha, device):
        from ..methods import MyMethod
        return MyMethod(n_neighbors=int(n_neighbors), alpha=alpha, device=device)
```

`main.py` 下次运行时会自动捡起来。

## 输出格式

- `results/{方法名}.csv`：明细结果，每行 = `(Dataset, Method, 参数..., AUROC, AveragePrecision, R-Precision, Max-F1, RunTime)`
- `analyze/{方法名}.xlsx`：每个数据集上 AUROC 最高的那组参数及其指标
- `summary.xlsx`：所有方法横向汇总，便于绘表

## License

MIT
