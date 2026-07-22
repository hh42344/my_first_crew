"""
outlier_detection.py - 高级异常值检测

这个文件的作用：
检测数据中的异常值（离群点），并提供多种检测方法。

包含的方法：
1. IQR 方法（四分位距法）- 适合有偏分布的数据
2. Z-score 方法（标准差法）- 适合正态分布的数据
3. 智能检测调度器 - 根据数据特征自动选择最佳方法
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Tuple


# ============================================================
# 第1步：IQR 方法（四分位距法）
# ============================================================

def detect_outliers_iqr(
    series: pd.Series,
    multiplier: float = 1.5
) -> Tuple[pd.Series, Dict]:
    """
    使用 IQR（四分位距）方法检测异常值。
    
    原理：
    1. 计算第一四分位数（Q1，25%位置）和第三四分位数（Q3，75%位置）
    2. IQR = Q3 - Q1
    3. 异常值范围：[Q1 - multiplier*IQR, Q3 + multiplier*IQR]
    4. 超出这个范围的值就是异常值
    
    参数：
        series: 一列数据
        multiplier: 倍数（默认1.5，更严格用1.5，更宽松用3.0）
    
    返回：
        (异常值掩码, 统计信息字典)
    """
    # 去掉 NaN
    clean_series = series.dropna()
    
    if len(clean_series) == 0:
        return pd.Series([False] * len(series), index=series.index), {}
    
    # 计算四分位数
    Q1 = clean_series.quantile(0.25)
    Q3 = clean_series.quantile(0.75)
    IQR = Q3 - Q1
    
    # 计算异常值边界
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    # 找出异常值
    outliers = (series < lower_bound) | (series > upper_bound)
    
    # 统计信息
    stats = {
        "method": "IQR",
        "Q1": round(Q1, 2),
        "Q3": round(Q3, 2),
        "IQR": round(IQR, 2),
        "lower_bound": round(lower_bound, 2),
        "upper_bound": round(upper_bound, 2),
        "outlier_count": outliers.sum(),
        "outlier_pct": round(outliers.sum() / len(clean_series) * 100, 2)
    }
    
    return outliers, stats


# ============================================================
# 第2步：Z-score 方法（标准差法）
# ============================================================

def detect_outliers_zscore(
    series: pd.Series,
    threshold: float = 3.0
) -> Tuple[pd.Series, Dict]:
    """
    使用 Z-score 方法检测异常值。
    
    原理：
    1. 计算均值（mean）和标准差（std）
    2. Z-score = (值 - 均值) / 标准差
    3. 如果 |Z-score| > threshold（默认3），就是异常值
    4. 这意味着这个值偏离均值超过3个标准差
    
    参数：
        series: 一列数据
        threshold: 阈值（默认3.0，更严格用2.5，更宽松用3.5）
    
    返回：
        (异常值掩码, 统计信息字典)
    """
    # 去掉 NaN
    clean_series = series.dropna()
    
    if len(clean_series) == 0:
        return pd.Series([False] * len(series), index=series.index), {}
    
    # 计算均值和标准差
    mean = clean_series.mean()
    std = clean_series.std()
    
    if std == 0:
        # 标准差为0，所有值都一样，没有异常值
        return pd.Series([False] * len(series), index=series.index), {}
    
    # 计算 Z-score
    z_scores = (series - mean) / std
    
    # 找出异常值
    outliers = z_scores.abs() > threshold
    
    # 统计信息
    stats = {
        "method": "Z-score",
        "mean": round(mean, 2),
        "std": round(std, 2),
        "threshold": threshold,
        "outlier_count": outliers.sum(),
        "outlier_pct": round(outliers.sum() / len(clean_series) * 100, 2)
    }
    
    return outliers, stats


# ============================================================
# 第3步：异常值处理策略
# ============================================================

def handle_outliers(
    series: pd.Series,
    outliers: pd.Series,
    strategy: str = "clip"
) -> pd.Series:
    """
    处理检测到的异常值。
    
    参数：
        series: 原始数据
        outliers: 异常值掩码（True 表示是异常值）
        strategy: 处理策略
            "clip"      - 截断（把异常值替换为边界值）
            "remove"    - 删除（把异常值替换为 NaN）
            "median"    - 用中位数替换
            "mean"      - 用平均数替换
    
    返回：
        处理后的数据
    """
    result = series.copy()
    
    if strategy == "clip":
        # 截断到边界值
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        result[result < lower_bound] = lower_bound
        result[result > upper_bound] = upper_bound
    
    elif strategy == "remove":
        # 替换为 NaN
        result[outliers] = np.nan
    
    elif strategy == "median":
        # 用中位数替换
        median_val = series.median()
        result[outliers] = median_val
    
    elif strategy == "mean":
        # 用平均数替换
        mean_val = series.mean()
        result[outliers] = mean_val
    
    else:
        raise ValueError(f"未知策略：{strategy}")
    
    return result


# ============================================================
# 第4步：智能异常值检测调度器
# ============================================================

def smart_detect_outliers(
    series: pd.Series,
    method: str = "auto"
) -> Tuple[pd.Series, Dict]:
    """
    智能异常值检测：根据数据特征自动选择最佳方法。
    
    参数：
        series: 一列数据
        method: 检测方法
            "auto"      - 自动选择
            "iqr"       - IQR 方法
            "zscore"    - Z-score 方法
    
    返回：
        (异常值掩码, 统计信息字典)
    """
    # 只处理数值类型
    numeric_series = pd.to_numeric(series, errors='coerce')
    if numeric_series.isna().all():
        return pd.Series([False] * len(series), index=series.index), {"error": "非数值列"}
    
    # 自动选择方法
    if method == "auto":
        # 计算偏度（skewness）
        clean_data = numeric_series.dropna()
        if len(clean_data) < 10:
            # 数据太少，用 IQR
            method = "iqr"
        else:
            skewness = clean_data.skew()
            
            # 如果偏度绝对值 > 1，说明数据有偏，用 IQR
            # 如果偏度绝对值 <= 1，说明数据接近正态分布，用 Z-score
            if abs(skewness) > 1:
                method = "iqr"
            else:
                method = "zscore"
    
    # 执行检测
    if method == "iqr":
        return detect_outliers_iqr(numeric_series)
    elif method == "zscore":
        return detect_outliers_zscore(numeric_series)
    else:
        raise ValueError(f"未知方法：{method}")


# ============================================================
# 第5步：批量检测整个 DataFrame
# ============================================================

def detect_outliers_dataframe(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "auto"
) -> Dict[str, Dict]:
    """
    检测整个 DataFrame 的异常值。
    
    参数：
        df: 数据框
        columns: 要检测的列名列表（None = 检测所有数值列）
        method: 检测方法
    
    返回：
        字典，结构如：
        {
            "列名1": {
                "outliers": [索引列表],
                "stats": {...}
            },
            ...
        }
    """
    results = {}
    
    # 如果没指定列，就检测所有数值列
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    for col in columns:
        if col not in df.columns:
            continue
        
        outliers_mask, stats = smart_detect_outliers(df[col], method=method)
        
        if "error" in stats:
            continue
        
        # 找出异常值的索引
        outlier_indices = df[col][outliers_mask].index.tolist()
        
        results[col] = {
            "outliers": outlier_indices,
            "outlier_count": len(outlier_indices),
            "stats": stats
        }
    
    return results


# ============================================================
# 第6步：生成异常值报告
# ============================================================

def generate_outlier_report(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "auto"
) -> str:
    """
    生成异常值检测报告。
    
    参数：
        df: 数据框
        columns: 要检测的列名列表
        method: 检测方法
    
    返回：
        Markdown 格式的报告字符串
    """
    results = detect_outliers_dataframe(df, columns, method)
    
    lines = []
    lines.append("# 📊 异常值检测报告")
    lines.append("")
    lines.append(f"**检测方法**：{method.upper()}")
    lines.append(f"**数据行数**：{len(df)}")
    lines.append("")
    
    if not results:
        lines.append("✅ 未发现异常值")
        return "\n".join(lines)
    
    # 汇总
    total_outliers = sum(r["outlier_count"] for r in results.values())
    lines.append(f"## 一、总体情况")
    lines.append("")
    lines.append(f"- **检测列数**：{len(results)}")
    lines.append(f"- **异常值总数**：{total_outliers}")
    lines.append("")
    
    # 各列详情
    lines.append("## 二、各列异常值详情")
    lines.append("")
    lines.append("| 列名 | 方法 | 异常值数量 | 比例 | 下界 | 上界 |")
    lines.append("|------|------|------------|------|------|------|")
    
    for col_name, info in results.items():
        stats = info["stats"]
        method_name = stats.get("method", method.upper())
        count = info["outlier_count"]
        pct = stats.get("outlier_pct", 0)
        lower = stats.get("lower_bound", "N/A")
        upper = stats.get("upper_bound", "N/A")
        
        lines.append(f"| {col_name} | {method_name} | {count} | {pct}% | {lower} | {upper} |")
    
    lines.append("")
    
    # 异常值示例
    lines.append("## 三、异常值示例（每列前5个）")
    lines.append("")
    
    for col_name, info in results.items():
        if info["outlier_count"] == 0:
            continue
        
        lines.append(f"### {col_name}")
        lines.append("")
        
        # 显示前5个异常值
        outlier_indices = info["outliers"][:5]
        outlier_values = df.loc[outlier_indices, col_name]
        
        lines.append("| 索引 | 值 |")
        lines.append("|------|-----|")
        for idx, val in outlier_values.items():
            lines.append(f"| {idx} | {val} |")
        
        lines.append("")
    
    lines.append("=" * 50)
    lines.append("💡 提示：可以使用 handle_outliers() 函数处理这些异常值")
    
    return "\n".join(lines)


# ============================================================
# 测试代码
# ============================================================

if __name__ == "__main__":
    # 创建测试数据
    np.random.seed(42)
    
    # 正常数据
    normal_data = np.random.normal(100, 15, 1000)
    
    # 添加一些异常值
    normal_data = np.append(normal_data, [200, 250, 300, -50, -100])
    
    test_df = pd.DataFrame({
        "normal": normal_data,
        "skewed": np.random.exponential(10, 1005),  # 偏态分布
        "categorical": np.random.choice(["A", "B", "C"], 1005)
    })
    
    print("=" * 60)
    print("测试1：自动选择方法")
    print("=" * 60)
    
    # 测试 normal 列（应该用 Z-score）
    outliers_mask, stats = smart_detect_outliers(test_df["normal"], method="auto")
    print(f"\nnormal 列（正态分布）：")
    print(f"  方法：{stats.get('method', 'N/A')}")
    print(f"  异常值数量：{stats.get('outlier_count', 0)}")
    print(f"  异常值比例：{stats.get('outlier_pct', 0)}%")
    
    # 测试 skewed 列（应该用 IQR）
    outliers_mask, stats = smart_detect_outliers(test_df["skewed"], method="auto")
    print(f"\nskewed 列（偏态分布）：")
    print(f"  方法：{stats.get('method', 'N/A')}")
    print(f"  异常值数量：{stats.get('outlier_count', 0)}")
    print(f"  异常值比例：{stats.get('outlier_pct', 0)}%")
    
    print("\n" + "=" * 60)
    print("测试2：批量检测")
    print("=" * 60)
    
    results = detect_outliers_dataframe(test_df, columns=["normal", "skewed"])
    for col, info in results.items():
        print(f"\n{col}: {info['outlier_count']} 个异常值")
    
    print("\n" + "=" * 60)
    print("测试3：生成报告")
    print("=" * 60)
    
    report = generate_outlier_report(test_df, columns=["normal", "skewed"])
    print(report[:800])  # 只显示前800个字符