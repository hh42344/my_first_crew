"""
missing_imputation.py - 高级缺失值填充

这个文件的作用：
不再只是简单的 median/mode 填充，而是提供多种更智能的填充方法
根据数据类型自动选择最合适的填充策略。

包含的方法：
1. KNN 插值       - 找 k 个最近邻，用它们的值加权平均
2. 前向/后向填充   - 用前一个/后一个值填充（适合时间序列数据）
3. 线性插值        - 用前后值连一条直线来估算中间缺失的值
4. 统计量填充      - 中位数/众数/平均数（作为保底方案）
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, Callable

# 复用 type_infer.py 的类型推断函数，避免重复写同样的逻辑
# try/except 的意思是：
# 先尝试方式1（作为包被导入时用），如果不行就用方式2（直接运行文件时用）
try:
    from .type_infer import infer_column_type  # 方式1：被 CrewAI 或其他模块导入时用
except ImportError:
    from type_infer import infer_column_type   # 方式2：直接 python 运行这个文件时用


# ============================================================
# 第1步：简单的 KNN 插值（不使用外部库）
# ============================================================

def knn_impute(df: pd.DataFrame, column: str, k: int = 5) -> pd.Series:
    """
    用 KNN（K近邻）方法填充缺失值。
    
    原理：
    1. 找出和"有缺失的那一行"最相似的 k 行（在其他列上最接近）
    2. 用这 k 行的平均值来填充缺失值
    
    参数：
        df: 数据框
        column: 需要填充的列名
        k: 用几个邻居来投票（默认5个）
    
    返回：
        填充后的列（pd.Series）
    """
    series = df[column].copy()
    
    # 如果这一列没有缺失值，直接返回
    if series.notna().all():
        return series
    
    # 找出所有数值列（因为只能用数值列来计算"相似度"）
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # 排除要填充的列本身（不能拿它自己来算相似度）
    if column in numeric_cols:
        numeric_cols.remove(column)
    
    # 如果没有其他数值列可用，就退回到中位数填充
    if len(numeric_cols) == 0:
        print(f"   ⚠️ '{column}' 没有其他数值列可用来计算相似度，回退到中位数填充")
        return series.fillna(series.median())
    
    # 找哪些行有缺失值
    missing_idx = series[series.isna()].index
    
    # 准备用来算"相似度"的数据（只选数值列，并去掉有缺失的行）
    # 因为邻居必须是没有缺失的行
    complete_rows = df[numeric_cols].dropna()
    
    if len(complete_rows) < k:
        print(f"   ⚠️ 完整行不足 {k} 个，回退到中位数填充")
        return series.fillna(series.median())
    
    # 对每一个缺失值，找 k 个最近邻
    for idx in missing_idx:
        # 取出这一行的其他数值列的值
        row_values = df.loc[idx, numeric_cols]
        
        # 如果这一行在其他数值列也有缺失，跳过（找不到邻居）
        if row_values.isna().any():
            series[idx] = series.median()
            continue
        
        # 计算这一行和所有完整行的"距离"
        # 距离 = 各列差值的平方和（欧几里得距离）
        distances = complete_rows.subtract(row_values).pow(2).sum(axis=1)
        
        # 找出距离最近的 k 个邻居
        nearest_k = distances.nsmallest(k).index
        
        # 用这 k 个邻居在目标列上的平均值来填充
        fill_value = df.loc[nearest_k, column].mean()
        series[idx] = fill_value
    
    return series


# ============================================================
# 第2步：前向填充 + 后向填充（适合时间序列数据）
# ============================================================

def forward_fill(series: pd.Series, max_gap: Optional[int] = None) -> pd.Series:
    """
    前向填充：用前一个值填充后面的缺失值。
    比如 [1, NaN, NaN, 4] → [1, 1, 1, 4]
    
    参数：
        series: 一列数据
        max_gap: 最多填充连续多少个缺失值（None = 不限）
    
    返回：
        填充后的列
    """
    if max_gap is None:
        return series.ffill()
    
    # 有限制的情况：只填充连续缺失不超过 max_gap 个的情况
    result = series.copy()
    
    # 标记连续缺失的组
    is_nan = result.isna()
    groups = (is_nan != is_nan.shift()).cumsum()
    
    for group_id in groups[is_nan].unique():
        # 这一组连续缺失的索引
        nan_indices = groups[groups == group_id].index
        gap_size = len(nan_indices)
        
        if gap_size <= max_gap:
            # 填充这一组
            result.loc[nan_indices] = result.loc[nan_indices[0] - 1] if nan_indices[0] > 0 else np.nan
    
    return result


def backward_fill(series: pd.Series, max_gap: Optional[int] = None) -> pd.Series:
    """
    后向填充：用后一个值填充前面的缺失值。
    比如 [1, NaN, NaN, 4] → [1, 4, 4, 4]
    
    参数：
        series: 一列数据
        max_gap: 最多填充连续多少个缺失值（None = 不限）
    
    返回：
        填充后的列
    """
    if max_gap is None:
        return series.bfill()
    
    result = series.copy()
    is_nan = result.isna()
    groups = (is_nan != is_nan.shift()).cumsum()
    
    for group_id in groups[is_nan].unique():
        nan_indices = groups[groups == group_id].index
        gap_size = len(nan_indices)
        
        if gap_size <= max_gap:
            result.loc[nan_indices] = result.loc[nan_indices[-1] + 1] if nan_indices[-1] < len(series) - 1 else np.nan
    
    return result


# ============================================================
# 第3步：线性插值
# ============================================================

def linear_interpolate(series: pd.Series) -> pd.Series:
    """
    线性插值：用缺失值前后两个值连一条直线，估算中间的值。
    比如 [1, NaN, NaN, 4] → [1, 2, 3, 4]（因为 1→4 是直线上升）
    
    参数：
        series: 一列数据
    
    返回：
        填充后的列
    """
    return series.interpolate(method="linear")


# ============================================================
# 第4步：智能填充调度器
# ============================================================

def smart_impute(
    df: pd.DataFrame,
    column: str,
    strategy: str = "auto",
    **kwargs
) -> pd.Series:
    """
    智能缺失值填充：根据列的数据特征自动选择最佳填充方法。
    
    参数：
        df: 数据框
        column: 要填充的列名
        strategy: 填充策略
            "auto"       - 自动选择
            "median"     - 中位数填充
            "mean"       - 平均数填充
            "mode"       - 众数填充
            "knn"        - KNN 插值
            "ffill"      - 前向填充
            "bfill"      - 后向填充
            "linear"     - 线性插值
            "quadratic"  - 二次插值
        **kwargs: 其他参数（比如 knn 的 k 值）
    
    返回：
        填充后的列
    """
    series = df[column].copy()
    
    # 如果没有缺失值，直接返回
    if series.notna().all():
        return series
    
    # 先推断类型，只对数值类型做转换
    col_type = infer_column_type(series, column)
    
    # 只对 continuous/discrete 类型强制转为数值（处理 "ERROR" 等非数值数据）
    if col_type in ("continuous", "discrete"):
        numeric_series = pd.to_numeric(series, errors='coerce')
        if numeric_series.isna().sum() > series.isna().sum():
            # 有非数值数据，用转换后的数值序列（非数值变成 NaN）
            series = numeric_series
    
    missing_count = series.isna().sum()
    total_count = len(series)
    missing_pct = missing_count / total_count * 100
    
    print(f"   📌 '{column}'：{missing_count} 个缺失值（{missing_pct:.1f}%）")
    
    # ---------- 自动选择策略 ----------
    if strategy == "auto":
        col_type = infer_column_type(series, column)
        missing_pct = series.isna().sum() / len(series)
        
        print(f"      推断类型：{col_type}，缺失比例：{missing_pct:.1%}")
        
        # 根据类型和缺失比例选择方法
        if col_type == "datetime":
            # 日期类型：用前向/后向填充或线性插值
            if missing_pct < 0.05:
                return forward_fill(series, max_gap=3)
            else:
                return series.fillna(series.mode()[0] if not series.mode().empty else "未知")
        
        elif col_type in ("continuous", "discrete"):
            # 数值类型：用 KNN 或线性插值或中位数
            if missing_pct < 0.3:
                # 缺失少于30%，尝试 KNN
                try:
                    k = kwargs.get("k", 5)
                    return knn_impute(df, column, k=k)
                except Exception as e:
                    print(f"      KNN 失败（{e}），回退到线性插值")
                    return linear_interpolate(series)
            else:
                # 缺失超过30%，用中位数
                return series.fillna(series.median())
        
        elif col_type == "categorical":
            # 分类类型：用众数填充
            mode_val = series.mode()[0] if not series.mode().empty else "未知"
            return series.fillna(mode_val)
        
        else:
            # 文本类型：标记为"缺失"
            return series.fillna("缺失")
    
    # ---------- 手动指定策略 ----------
    elif strategy == "median":
        return series.fillna(series.median())
    
    elif strategy == "mean":
        return series.fillna(series.mean())
    
    elif strategy == "mode":
        mode_val = series.mode()[0] if not series.mode().empty else np.nan
        return series.fillna(mode_val)
    
    elif strategy == "knn":
        k = kwargs.get("k", 5)
        return knn_impute(df, column, k=k)
    
    elif strategy == "ffill":
        max_gap = kwargs.get("max_gap", None)
        return forward_fill(series, max_gap=max_gap)
    
    elif strategy == "bfill":
        max_gap = kwargs.get("max_gap", None)
        return backward_fill(series, max_gap=max_gap)
    
    elif strategy == "linear":
        return linear_interpolate(series)
    
    else:
        print(f"   ⚠️ 未知策略 '{strategy}'，使用中位数填充")
        return series.fillna(series.median())


# ============================================================
# 批量填充整个 DataFrame
# ============================================================

def impute_dataframe(
    df: pd.DataFrame,
    strategies: Optional[dict] = None,
    **kwargs
) -> pd.DataFrame:
    """
    对整个 DataFrame 的每一列进行智能填充。
    
    参数：
        df: 数据框
        strategies: 可选，指定每列的填充策略
            格式：{"列名": "median", "列名2": "knn"}
            没指定的列用 "auto"
        **kwargs: 其他参数
    
    返回：
        填充后的 DataFrame
    """
    result = df.copy()
    
    if strategies is None:
        strategies = {}
    
    for col in result.columns:
        if result[col].isna().any():
            strategy = strategies.get(col, "auto")
            result[col] = smart_impute(result, col, strategy=strategy, **kwargs)
    
    return result


# ============================================================
# 测试代码
# ============================================================

if __name__ == "__main__":
    # 创建一个测试用的 DataFrame
    np.random.seed(42)
    
    test_data = {
        "name": ["张三", "李四", None, "赵六", "陈七"] * 2,
        "age": [25, None, 35, None, 45] * 2,
        "score": [85, 92, None, 88, None] * 2,
        "city": ["北京", "上海", "广州", None, "上海"] * 2,
        "date": pd.to_datetime(["2024-01-01", "2024-01-02", None, "2024-01-04", "2024-01-05"] * 2),
    }
    
    df = pd.DataFrame(test_data)
    print("=" * 50)
    print("原始数据（有缺失值）：")
    print("=" * 50)
    print(df)
    print()
    
    print("=" * 50)
    print("开始智能填充...")
    print("=" * 50)
    
    df_filled = impute_dataframe(df)
    
    print()
    print("=" * 50)
    print("填充后的数据：")
    print("=" * 50)
    print(df_filled)