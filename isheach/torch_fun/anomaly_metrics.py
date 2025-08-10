import numpy as np
import torch
import time
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score


def compute_auroc_vectorized(
        scores: torch.Tensor,
        labels: torch.Tensor
) -> torch.Tensor:
    """
    向量化计算多组输入的AUROC

    参数:
    scores : torch.Tensor (n, m)
        n组异常分数，每行对应一组异常检测结果
    labels : torch.Tensor (m,)
        真实标签，0=正常点，1=异常点

    返回:
    auroc : torch.Tensor (n,)
        每组输入的AUROC值
    """
    n, m = scores.shape
    labels_expanded = labels.expand(n, m)

    # 按分数降序排序 (每组独立排序)
    sorted_scores, sort_indices = torch.sort(scores, dim=1, descending=True)
    sorted_labels = torch.gather(labels_expanded, 1, sort_indices)

    # 计算累积TP和FP
    cum_tp = torch.cumsum(sorted_labels, dim=1)
    total_positives = labels.sum()
    total_negatives = m - total_positives

    # 如果没有异常点，返回0
    if total_positives == 0:
        return torch.zeros(n, device=scores.device)

    cum_fp = torch.arange(1, m + 1, device=scores.device).float().expand(n, m) - cum_tp

    # 计算TPR和FPR
    tpr = cum_tp / total_positives
    fpr = cum_fp / total_negatives

    # 添加端点 (0,0) 和 (1,1)
    tpr_padded = torch.cat([
        torch.zeros((n, 1), device=scores.device),
        tpr,
        torch.ones((n, 1), device=scores.device)
    ], dim=1)

    fpr_padded = torch.cat([
        torch.zeros((n, 1), device=scores.device),
        fpr,
        torch.ones((n, 1), device=scores.device)
    ], dim=1)

    # 使用梯形法则计算AUC
    auroc = torch.trapz(tpr_padded, fpr_padded, dim=1)
    return auroc


def compute_average_precision_vectorized(
        scores: torch.Tensor,
        labels: torch.Tensor
) -> torch.Tensor:
    """
    向量化计算多组输入的Average Precision

    参数:
    scores : torch.Tensor (n, m)
        n组异常分数，每行对应一组异常检测结果
    labels : torch.Tensor (m,)
        真实标签，0=正常点，1=异常点

    返回:
    ap : torch.Tensor (n,)
        每组输入的AP值
    """
    n, m = scores.shape
    labels_expanded = labels.expand(n, m)

    # 按分数降序排序 (每组独立排序)
    sorted_scores, sort_indices = torch.sort(scores, dim=1, descending=True)
    sorted_labels = torch.gather(labels_expanded, 1, sort_indices)

    # 计算累积TP
    cum_tp = torch.cumsum(sorted_labels, dim=1)
    total_positives = labels.sum()

    # 如果没有异常点，返回0
    if total_positives == 0:
        return torch.zeros(n, device=scores.device)

    # 计算精确率和召回率
    precision = cum_tp / torch.arange(1, m + 1, device=scores.device).float().expand(n, m)
    recall = cum_tp / total_positives

    # 添加端点
    precision_padded = torch.cat([
        torch.ones((n, 1), device=scores.device),
        precision,
        torch.zeros((n, 1), device=scores.device)
    ], dim=1)

    recall_padded = torch.cat([
        torch.zeros((n, 1), device=scores.device),
        recall,
        torch.ones((n, 1), device=scores.device)
    ], dim=1)

    # 计算AP (使用梯形法则)
    ap = torch.sum((recall_padded[:, 1:] - recall_padded[:, :-1]) * precision_padded[:, 1:], dim=1)
    return ap


def compute_r_precision_vectorized(
        scores: torch.Tensor,
        labels: torch.Tensor
) -> torch.Tensor:
    """
    向量化计算多组输入的R-Precision

    参数:
    scores : torch.Tensor (n, m)
        n组异常分数，每行对应一组异常检测结果
    labels : torch.Tensor (m,)
        真实标签，0=正常点，1=异常点

    返回:
    r_precision : torch.Tensor (n,)
        每组输入的R-Precision值
    """
    n, m = scores.shape
    labels_expanded = labels.expand(n, m)

    # 按分数降序排序 (每组独立排序)
    sorted_scores, sort_indices = torch.sort(scores, dim=1, descending=True)
    sorted_labels = torch.gather(labels_expanded, 1, sort_indices)

    total_positives = labels.sum()
    r = min(int(total_positives.item()), m)

    # 如果没有异常点或样本，返回0
    if r == 0:
        return torch.zeros(n, device=scores.device)

    # 计算前R个样本中的正例比例
    r_precision = torch.sum(sorted_labels[:, :r], dim=1) / r
    return r_precision


def compute_max_f1_vectorized(
        scores: torch.Tensor,
        labels: torch.Tensor
) -> torch.Tensor:
    """
    向量化计算多组输入的最大F1分数

    参数:
    scores : torch.Tensor (n, m)
        n组异常分数，每行对应一组异常检测结果
    labels : torch.Tensor (m,)
        真实标签，0=正常点，1=异常点

    返回:
    max_f1 : torch.Tensor (n,)
        每组输入的最大F1值
    """
    n, m = scores.shape
    labels_expanded = labels.expand(n, m)

    # 按分数降序排序 (每组独立排序)
    sorted_scores, sort_indices = torch.sort(scores, dim=1, descending=True)
    sorted_labels = torch.gather(labels_expanded, 1, sort_indices)

    # 计算累积TP
    cum_tp = torch.cumsum(sorted_labels, dim=1)
    total_positives = labels.sum()

    # 如果没有异常点，返回0
    if total_positives == 0:
        return torch.zeros(n, device=scores.device)

    # 计算精确率和召回率
    precision = cum_tp / torch.arange(1, m + 1, device=scores.device).float().expand(n, m)
    recall = cum_tp / total_positives

    # 计算F1分数 (避免除零)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)

    # 返回每组最大F1值
    max_f1, _ = torch.max(f1, dim=1)
    return max_f1


def compute_metrics_vectorized(
        anomaly_scores: np.ndarray,
        ground_truth: np.ndarray,
        device: str = 'auto'
) -> np.ndarray:
    """
    向量化计算多组异常分数的评估指标

    参数:
    anomaly_scores : numpy.ndarray (n, m)
        n组异常分数，每行对应一组异常检测结果
    ground_truth : numpy.ndarray (m,)
        真实标签，0=正常点，1=异常点
    device : str, optional
        计算设备 ('cpu', 'cuda', 或 'auto')

    返回:
    results : numpy.ndarray (n, 4)
        每行对应一组结果的[AUROC, AP, R-Precision, Max-F1]
    """
    # 自动选择设备
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 确保输入为NumPy数组
    if not isinstance(anomaly_scores, np.ndarray):
        anomaly_scores = np.array(anomaly_scores)
    if not isinstance(ground_truth, np.ndarray):
        ground_truth = np.array(ground_truth)

    # 处理单组输入 (n=1)
    if anomaly_scores.ndim == 1:
        anomaly_scores = anomaly_scores[np.newaxis, :]

    # 转换数据为PyTorch张量
    scores = torch.from_numpy(anomaly_scores).float().to(device)
    labels = torch.from_numpy(ground_truth).float().to(device)

    # 分别计算各项指标
    auroc = compute_auroc_vectorized(scores, labels)
    ap = compute_average_precision_vectorized(scores, labels)
    r_precision = compute_r_precision_vectorized(scores, labels)
    max_f1 = compute_max_f1_vectorized(scores, labels)

    # 组合所有结果
    results = torch.stack([auroc, ap, r_precision, max_f1], dim=1)
    return results.cpu().numpy()


def _test():
    """主函数：验证向量化实现与scikit-learn的一致性"""
    # 生成测试数据
    np.random.seed(1127)
    torch.manual_seed(1127)

    # 创建1000个样本 (10%为异常点)
    n_samples = 1000
    labels = np.zeros(n_samples)
    anomaly_indices = np.random.choice(n_samples, size=100, replace=False)
    labels[anomaly_indices] = 1

    # 生成100组不同的异常分数
    n_series = 100
    anomaly_scores = np.random.rand(n_series, n_samples)

    # 为异常点增加分数偏移
    for i in range(n_series):
        anomaly_scores[i, anomaly_indices] += 0.5

    print("===== 验证向量化实现与scikit-learn的一致性 =====")

    # 使用向量化实现计算
    start = time.time()
    vectorized_results = compute_metrics_vectorized(anomaly_scores, labels)
    vectorized_time = time.time() - start

    # 使用scikit-learn计算
    sklearn_results = []
    start = time.time()

    for i in range(n_series):
        scores = anomaly_scores[i]

        # AUROC
        auroc = roc_auc_score(labels, scores)

        # Average Precision
        ap = average_precision_score(labels, scores)

        # R-Precision
        r = int(labels.sum())
        if r > 0:
            top_indices = np.argsort(-scores)[:r]
            r_precision = labels[top_indices].mean()
        else:
            r_precision = 0.0

        # Max-F1
        thresholds = np.unique(scores)
        max_f1 = 0.0
        for thresh in thresholds:
            preds = (scores > thresh).astype(int)
            f1 = f1_score(labels, preds)
            if f1 > max_f1:
                max_f1 = f1

        sklearn_results.append([auroc, ap, r_precision, max_f1])

    sklearn_time = time.time() - start
    sklearn_results = np.array(sklearn_results)

    # 计算差异
    differences = np.abs(vectorized_results - sklearn_results)
    max_diff = np.max(differences)
    mean_diff = np.mean(differences)

    print(f"最大差异: {max_diff:.6f}")
    print(f"平均差异: {mean_diff:.6f}")
    print(f"向量化实现用时: {vectorized_time:.4f}秒")
    print(f"scikit-learn用时: {sklearn_time:.4f}秒")
    print(f"加速比: {sklearn_time / max(vectorized_time, 1e-6):.2f}x")

    # 打印第一组结果的详细比较
    print("\n第一组结果比较:")
    print(f"           {'AUROC':<10} {'AP':<10} {'R-Precision':<12} {'Max-F1':<10}")
    print(
        f"向量化:   {vectorized_results[0, 0]:.6f}  {vectorized_results[0, 1]:.6f}  {vectorized_results[0, 2]:.6f}      "
        f"{vectorized_results[0, 3]:.6f}")
    print(
        f"scikit:   {sklearn_results[0, 0]:.6f}  {sklearn_results[0, 1]:.6f}  {sklearn_results[0, 2]:.6f}      "
        f"{sklearn_results[0, 3]:.6f}")

    # 单独使用一个指标函数的示例
    print("\n单独使用AUROC计算函数示例:")
    auroc_values = compute_auroc_vectorized(
        torch.from_numpy(anomaly_scores).float().to('cuda'),
        torch.from_numpy(labels).float().to('cuda')
    ).cpu().numpy()
    print(f"第一组的AUROC: {auroc_values[0]:.6f}")


if __name__ == "__main__":
    _test()
