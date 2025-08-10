import os
import pandas as pd
import argparse
from glob import glob

# 需要移动到前面的列名
PERFORMANCE_COLUMNS = [
    'AUROC',
    'Average Precision',
    'R-Precision',
    'Max-F1',
    '计算用时'
]


def process_file(file_path):
    """处理单个文件，调整列顺序"""
    try:
        # 根据文件类型读取数据
        if file_path.endswith('.xlsx'):
            df = pd.read_excel(file_path)
        elif file_path.endswith('.csv'):
            df = pd.read_csv(file_path, encoding='utf-8')
        else:
            print(f"⚠️ 不支持的文件类型: {file_path}")
            return False

        # 获取所有列名
        all_columns = df.columns.tolist()

        # 验证必要的列是否存在
        missing_columns = [col for col in PERFORMANCE_COLUMNS if col not in all_columns]
        if missing_columns:
            print(f"⚠️ 文件 {os.path.basename(file_path)} 缺少必要的列: {', '.join(missing_columns)}")
            return False

        # 分离性能指标列和其他列
        performance_cols = [col for col in PERFORMANCE_COLUMNS if col in all_columns]
        other_cols = [col for col in all_columns if col not in PERFORMANCE_COLUMNS]

        # 创建新的列顺序
        new_column_order = performance_cols + other_cols

        # 重新排列列
        df = df[new_column_order]

        # 保存回原文件
        if file_path.endswith('.xlsx'):
            df.to_excel(file_path, index=False)
        else:
            df.to_csv(file_path, index=False, encoding='utf-8')

        print(f"✅ 成功处理文件: {os.path.basename(file_path)}")
        return True

    except Exception as e:
        print(f"❌ 处理文件 {os.path.basename(file_path)} 时出错: {str(e)}")
        return False


def process_directory(directory_path):
    """处理目录中的所有Excel和CSV文件"""
    if not os.path.isdir(directory_path):
        print(f"❌ 目录不存在: {directory_path}")
        return

    print(f"🔍 开始处理目录: {directory_path}")

    # 获取所有Excel和CSV文件
    excel_files = glob(os.path.join(directory_path, '*.xlsx'))
    csv_files = glob(os.path.join(directory_path, '*.csv'))
    all_files = excel_files + csv_files

    if not all_files:
        print("⚠️ 未找到任何Excel或CSV文件")
        return

    print(f"📁 找到 {len(all_files)} 个文件需要处理")

    # 处理每个文件
    success_count = 0
    for file_path in all_files:
        if process_file(file_path):
            success_count += 1

    print(f"\n📊 处理完成: {success_count}/{len(all_files)} 个文件成功处理")


def main():
    process_directory(os.path.join(os.path.dirname(__file__), 'result'))


if __name__ == "__main__":
    main()




