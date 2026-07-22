"""
type_infer.py - 自动识别 CSV 每一列的数据类型

这个文件的作用：
当给一个 CSV 文件时，它能自动判断每一列是什么类型
比如 age 是"连续数值"，email 是"邮箱"，city 是"分类"等

以后去噪的时候，就根据这个类型来选择合适的方法。
"""

import pandas as pd
import numpy as np
import re
from datetime import datetime


# ============================================================
# 辅助函数：一些小判断工具
# ============================================================

def _is_integer_string(series: pd.Series) -> bool:
    """
    检查一列里的值"看起来"是不是全部是整数。
    比如 "123"、"456" 就算，但 "abc"、"12.5" 不算。
    """
    # 只取非空的值来判断
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    
    for val in non_null:
        val_str = str(val).strip()
        # 尝试把字符串转成整数，转不了就说明不是整数
        try:
            int(val_str)
        except ValueError:
            return False
    
    return True


def _count_unique_ratio(series: pd.Series) -> float:
    """
    计算一列中"唯一值的比例"。
    比如一列有100行，其中80个不同的值，比例就是 0.8
    
    这个比例可以帮助判断：
    - 比例接近 1（几乎全都不同）→ 可能是 ID 或 文本
    - 比例接近 0（很多重复）→ 可能是 分类
    """
    non_null = series.dropna()
    if len(non_null) == 0:
        return 0
    return len(non_null.unique()) / len(non_null)


def _has_email_pattern(series: pd.Series) -> bool:
    """
    检查一列是否包含邮箱地址（比如 xxx@xxx.xxx 这样的格式）。
    """
    email_pattern = re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
    non_null = series.dropna().astype(str)
    # 只要有一行匹配邮箱格式，就认为这列可能是邮箱
    return non_null.apply(lambda x: bool(email_pattern.match(x.strip()))).any()


def _can_parse_to_datetime(series: pd.Series) -> bool:
    """
    检查一列是否能被解析为日期时间。
    用 pandas 的 to_datetime 尝试转换，看会不会报错。
    """
    non_null = series.dropna().astype(str)
    if len(non_null) == 0:
        return False
    
    # 取样检查（最多取50个，避免太慢）
    sample = non_null.head(50)
    try:
        pd.to_datetime(sample)
        return True
    except (ValueError, TypeError):
        return False


def _is_numeric_series(series: pd.Series, threshold: float = 0.8) -> tuple:
    """
    检查一列是不是数值类型（比例制判断）。
    
    不是"全有或全无"，而是看"有多少比例的值能转成数字"。
    如果超过 threshold（默认80%）的值能转成数字，就认为是数值列。
    
    返回：(是否数值列, 可转数值比例, 转换后的Series)
    """
    non_null = series.dropna().astype(str)
    if len(non_null) == 0:
        return False, 0.0, series
    
    # 尝试把每个值转成数字
    numeric_series = pd.to_numeric(non_null, errors='coerce')
    numeric_count = numeric_series.notna().sum()
    ratio = numeric_count / len(non_null)
    
    if ratio >= threshold:
        return True, ratio, numeric_series
    else:
        return False, ratio, series


# ============================================================
# 列名提示表：根据列名帮助判断类型
# ============================================================

_COLUMN_NAME_HINTS = {
    # 列名（小写） → 建议的类型
    "quantity": "discrete",
    "count": "discrete",
    "times": "discrete",
    "frequency": "discrete",
    "number": "discrete",
    "qty": "discrete",
    "price": "continuous",
    "amount": "continuous",
    "spent": "continuous",
    "total": "continuous",
    "cost": "continuous",
    "salary": "continuous",
    "income": "continuous",
    "rate": "continuous",
    "temperature": "continuous",
    "score": "continuous",
    "age": "continuous",
    "year": "discrete",
    "month": "discrete",
    "day": "discrete",
    "item": "categorical",
    "category": "categorical",
    "type": "categorical",
    "method": "categorical",
    "payment": "categorical",
    "location": "categorical",
    "city": "categorical",
    "country": "categorical",
    "gender": "categorical",
    "status": "categorical",
    "color": "categorical",
    "name": "text",
    "address": "text",
    "description": "text",
    "comment": "text",
    "note": "text",
}


# ============================================================
# 主函数：推断一列的类型
# ============================================================

def infer_column_type(series: pd.Series, col_name: str = "") -> str:
    """
    自动推断一列的数据类型。
    
    参数：
        series: pandas Series，一列数据
        col_name: 列名（可选），可以用来辅助判断
        
    返回值：
        字符串，表示类型。可能是：
        "id"          - 标识符（如 user_id、订单号）
        "email"       - 邮箱地址
        "datetime"    - 日期时间
        "boolean"     - 布尔值（是/否、True/False）
        "continuous"  - 连续数值（如年龄、分数）
        "discrete"    - 离散数值（如数量、次数）
        "categorical" - 分类（如城市、性别）
        "text"        - 自由文本（如姓名、地址）
        "unknown"     - 无法判断
    """
    
    # ---------- 第1步：检查列名是否有提示 ----------
    col_lower = col_name.lower().strip()
    
    # 如果列名包含 "id"，很可能就是标识符
    if col_lower == "id" or col_lower.endswith("_id") or col_lower.endswith("id"):
        return "id"
    
    # 如果列名包含 "email" 或 "mail"
    if "email" in col_lower or "mail" in col_lower:
        return "email"
    
    # 如果列名包含 "date" 或 "time"
    if "date" in col_lower or "time" in col_lower:
        return "datetime"
    
    # 检查列名提示表：看列名是否在已知列表中
    # 比如 "quantity" → discrete, "price" → continuous, "item" → categorical
    if col_lower in _COLUMN_NAME_HINTS:
        return _COLUMN_NAME_HINTS[col_lower]
    
    # ---------- 第2步：根据数据内容来判断 ----------
    non_null = series.dropna()
    if len(non_null) == 0:
        return "unknown"
    
    # 2a. 检查是不是邮箱格式
    if _has_email_pattern(series):
        return "email"
    
    # 2b. 检查是不是日期
    if _can_parse_to_datetime(series):
        return "datetime"
    
    # 2c. 检查是不是数值（比例制判断）
    is_numeric, numeric_ratio, numeric_vals = _is_numeric_series(series)
    if is_numeric:
        unique_ratio = _count_unique_ratio(series)
        
        # 唯一值比例很高（比如 >0.9），可能是 ID
        if unique_ratio > 0.9 and len(non_null) > 10:
            return "id"
        
        # 尝试判断是连续还是离散
        # 转为数值后检查小数
        numeric_vals = numeric_vals.dropna()
        if len(numeric_vals) == 0:
            return "unknown"
        
        # 检查有没有小数（小数点后非0）
        has_decimal = (numeric_vals % 1 != 0).any()
        
        # 唯一值很少（比如 <20 个不同值），可能是离散数值
        unique_count = len(numeric_vals.unique())
        
        if has_decimal:
            return "continuous"
        elif unique_count <= 20:
            return "discrete"
        else:
            return "continuous"
    
    # 2d. 检查是不是布尔值
    unique_vals = set(str(v).strip().lower() for v in non_null if pd.notna(v))
    bool_sets = [
        {"true", "false"},
        {"yes", "no"},
        {"是", "否"},
        {"1", "0"},
        {"t", "f"},
    ]
    for bool_set in bool_sets:
        if unique_vals.issubset(bool_set) or unique_vals == bool_set:
            return "boolean"
    
    # 2e. 检查是不是分类（唯一值少）
    unique_ratio = _count_unique_ratio(series)
    if unique_ratio < 0.05 or len(non_null.unique()) < 20:
        return "categorical"
    
    # 2f. 剩下的都算文本
    return "text"


# ============================================================
# 批量分析：分析整个 DataFrame
# ============================================================

def analyze_dataframe(df: pd.DataFrame) -> dict:
    """
    分析整个 DataFrame 的每一列，返回一个字典。
    
    参数：
        df: pandas DataFrame
        
    返回值：
        字典，结构如：
        {
            "列名1": {
                "type": "continuous",
                "unique_ratio": 0.5,
                "missing_count": 3,
                "missing_pct": 3.0
            },
            ...
        }
    """
    result = {}
    
    for col_name in df.columns:
        series = df[col_name]
        
        # 1. 推断类型
        col_type = infer_column_type(series, col_name)
        
        # 2. 统计数据质量
        total = len(series)
        missing = series.isnull().sum()
        
        col_info = {
            "type": col_type,
            "unique_ratio": round(_count_unique_ratio(series), 4),
            "missing_count": int(missing),
            "missing_pct": round(missing / total * 100, 2) if total > 0 else 0,
        }
        
        # 如果是数值类型，额外记录一些统计信息
        if col_type in ("continuous", "discrete", "id"):
            numeric_vals = pd.to_numeric(series.dropna(), errors='coerce').dropna()
            if len(numeric_vals) > 0:
                col_info["min"] = round(float(numeric_vals.min()), 2)
                col_info["max"] = round(float(numeric_vals.max()), 2)
                col_info["mean"] = round(float(numeric_vals.mean()), 2)
                col_info["median"] = round(float(numeric_vals.median()), 2)
        
        result[col_name] = col_info
    
    return result


# ============================================================
# 打印分析结果（更友好地展示）
# ============================================================

def print_analysis(df: pd.DataFrame) -> str:
    """
    分析 DataFrame 并返回一个可读性好的报告字符串。
    可以直接 print 出来看。
    """
    analysis = analyze_dataframe(df)
    
    lines = []
    lines.append("=" * 60)
    lines.append("📊 数据列类型分析报告")
    lines.append("=" * 60)
    lines.append(f"总行数：{len(df)}，总列数：{len(df.columns)}")
    lines.append("")
    
    for col_name, info in analysis.items():
        col_type = info["type"]
        # 根据类型显示不同的图标
        type_icon = {
            "id": "🆔",
            "email": "📧",
            "datetime": "📅",
            "boolean": "🔘",
            "continuous": "📈",
            "discrete": "🔢",
            "categorical": "🏷",
            "text": "📝",
            "unknown": "❓",
        }.get(col_type, "❓")
        
        lines.append(f"{type_icon} {col_name}")
        lines.append(f"   类型：{col_type}")
        lines.append(f"   缺失：{info['missing_count']} 个 ({info['missing_pct']}%)")
        lines.append(f"   唯一值比例：{info['unique_ratio']}")
        
        if "min" in info:
            lines.append(f"   范围：{info['min']} ~ {info['max']}")
            lines.append(f"   平均值：{info['mean']}，中位数：{info['median']}")
        
        lines.append("")
    
    lines.append("=" * 60)
    return "\n".join(lines)


# ============================================================
# 测试代码（直接运行这个文件时会执行）
# ============================================================

if __name__ == "__main__":
    # # 创建一个测试用的 DataFrame
    # test_data = {
    #     "user_id": [1, 2, 3, 4, 5],
    #     "name": ["张三", "李四", "王五", "赵六", "陈七"],
    #     "age": [25, 30, None, 40, 55],
    #     "city": ["北京", "上海", "广州", "北京", "上海"],
    #     "register_date": ["2024-01-01", "2024/02/15", "20240320", None, "2024-05-01"],
    #     "email": ["a@test.com", "b@test.com", None, "invalid", "c@test.com"],
    #     "score": [85, 92, 78, -10, 150],
    #     "is_active": ["是", "否", "是", "是", "否"],
    # }
    
    df = pd.read_csv("dirty_cafe_sales.csv")
    print(print_analysis(df))