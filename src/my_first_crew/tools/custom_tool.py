import json
import urllib.request
import urllib.error
import urllib.parse
from typing import Type
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
import pandas as pd
import numpy as np
import re
from datetime import datetime

# 导入新的智能工具（兼容两种导入方式）
try:
    # 方式1：作为 CrewAI 包的一部分被导入时用
    from .type_infer import print_analysis, analyze_dataframe
    from .missing_imputation import impute_dataframe
    from .outlier_detection import detect_outliers_dataframe, generate_outlier_report, handle_outliers
except ImportError:
    # 方式2：直接运行文件时用
    from type_infer import print_analysis, analyze_dataframe
    from missing_imputation import impute_dataframe
    from outlier_detection import detect_outliers_dataframe, generate_outlier_report, handle_outliers

# 1. 示例工具（保留供参考）
class MyCustomToolInput(BaseModel):
    """Input schema for MyCustomTool."""
    argument: str = Field(..., description="Description of the argument.")

class MyCustomTool(BaseTool):
    name: str = "Name of my tool"
    description: str = (
        "Clear description for what this tool is useful for, your agent will need this information to use it."
    )
    args_schema: Type[BaseModel] = MyCustomToolInput

    def _run(self, argument: str) -> str:
        return "this is an example of a tool output, ignore it and move along."


# 2. 天气工具
# 存储最近查询的城市历史记录（最多保留 50 条）
_query_history: list[str] = []
_MAX_HISTORY = 50


def _add_to_history(city: str) -> None:
    """将城市添加到查询历史记录（最近查询的排在前面）"""
    global _query_history
    if city in _query_history:
        _query_history.remove(city)
    _query_history.insert(0, city)
    if len(_query_history) > _MAX_HISTORY:
        _query_history = _query_history[:_MAX_HISTORY]


def get_weather(city: str) -> str:
    """获取指定城市的实时天气信息（使用 wttr.in 免费 API）"""
    try:
        encoded_city = urllib.parse.quote(city.strip())
        url = f"https://wttr.in/{encoded_city}?format=j1"

        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        current = data["current_condition"][0]

        temp = current["temp_C"]
        feels_like = current["FeelsLikeC"]
        humidity = current["humidity"]
        wind_speed = current["windspeedKmph"]
        wind_dir = current["winddir16Point"]
        desc = current["weatherDesc"][0]["value"]
        obs_time = current["observation_time"]
        pressure = current["pressure"]

        result = (
            f"📍 {city} 实时天气\n"
            f"🌡 温度：{temp}°C（体感 {feels_like}°C）\n"
            f"🌤 天气：{desc}\n"
            f"💧 湿度：{humidity}%\n"
            f"🌬 风速：{wind_speed} km/h（{wind_dir}）\n"
            f"🔽 气压：{pressure} hPa\n"
            f"🕐 观测时间（UTC）：{obs_time}"
        )

    except urllib.error.HTTPError as e:
        if e.code == 404:
            return f"❌ 未找到城市「{city}」的天气信息，请检查城市名称是否正确（建议使用英文或拼音，如 'Beijing'、'Shanghai'）。"
        return f"❌ HTTP 错误 {e.code}：无法获取天气数据。"
    except urllib.error.URLError:
        return "❌ 网络连接失败，请检查网络。"
    except Exception as e:
        return f"❌ 获取天气失败：{e}"
    else:
        _add_to_history(city)
        return result


def get_history(limit: int = 10) -> str:
    """获取最近查询的城市历史记录"""
    if not _query_history:
        return "📭 暂无查询历史。"

    limit = max(1, min(limit, _MAX_HISTORY))
    recent = _query_history[:limit]

    lines = ["📋 最近查询的城市历史："]
    for i, city in enumerate(recent, 1):
        lines.append(f"{i}. {city}")

    lines.append(f"\n（共 {len(_query_history)} 条记录）")
    return "\n".join(lines)


# 3.清洗数据工具
def clean_data(file_path: str) -> str:
    """
    读取CSV文件，执行数据清洗，返回清洗报告。
    """
    try:
        # 1. 读取数据
        df = pd.read_csv(file_path, encoding="utf-8")
        original_rows = len(df)
        report = []
        
        report.append(f"📊 原始数据：{original_rows} 行，{len(df.columns)} 列")
        report.append(f"📋 列名：{', '.join(df.columns.tolist())}")
        report.append("=" * 50)
        
        # 2. 缺失值统计与处理
        missing_before = df.isnull().sum().sum()
        # 年龄：用中位数填充
        if 'age' in df.columns:
            df['age'] = df['age'].fillna(df['age'].median())
        # 注册日期：用众数填充
        if 'register_date' in df.columns:
            df['register_date'] = df['register_date'].fillna(df['register_date'].mode()[0] if not df['register_date'].mode().empty else "未知")
        missing_after = df.isnull().sum().sum()
        report.append(f"🧹 缺失值处理：{missing_before} → {missing_after}（已填充）")
        
        # 3. 异常值处理
        # 年龄：限制在 16-100 之间
        if 'age' in df.columns:
            median_age = df['age'].median()
            df.loc[(df['age'] < 16) | (df['age'] > 100), 'age'] = median_age
            report.append(f"📏 年龄异常值已修正（限制 16-100，超出者替换为中位数 {median_age}）")
        
        # 评分：限制在 0-100 之间
        if 'score' in df.columns:
            median_score = df['score'].median()
            df.loc[(df['score'] < 0) | (df['score'] > 100), 'score'] = median_score
            report.append(f"📏 评分异常值已修正（限制 0-100，超出者替换为中位数 {median_score}）")
        
        # 4. 重复行处理
        dup_before = df.duplicated().sum()
        df = df.drop_duplicates()
        dup_after = df.duplicated().sum()
        report.append(f"🔁 重复行：{dup_before} 行已删除")
        
        # 5. 日期格式统一
        if 'register_date' in df.columns:
            def clean_date(date_str):
                if pd.isna(date_str):
                    return date_str
                date_str = str(date_str).strip()
                for fmt in ["%Y/%m/%d", "%Y-%m-%d", "%Y%m%d"]:
                    try:
                        return datetime.strptime(date_str, fmt).strftime("%Y-%m-%d")
                    except (ValueError, TypeError):
                        continue
                return date_str  # 无法解析的保留原样
            
            df['register_date'] = df['register_date'].apply(clean_date)
            report.append("📅 日期格式已统一为 YYYY-MM-DD")
        
        # 6. 邮箱格式校验
        if 'email' in df.columns:
            def is_valid_email(email):
                if pd.isna(email) or not isinstance(email, str):
                    return False
                pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
                return re.match(pattern, email.strip()) is not None
            
            invalid_count = df[~df['email'].apply(is_valid_email)].shape[0]
            df.loc[~df['email'].apply(is_valid_email), 'email'] = 'invalid@example.com'
            report.append(f"📧 无效邮箱已修正：{invalid_count} 条 → invalid@example.com")
        
        # 7. 保存清洗后的数据
        cleaned_path = file_path.replace(".csv", "_cleaned.csv")
        df.to_csv(cleaned_path, index=False, encoding="utf-8-sig")
        
        report.append("=" * 50)
        report.append(f"✅ 清洗完成！")
        report.append(f"📊 最终行数：{len(df)}（删除了 {original_rows - len(df)} 行）")
        report.append(f"💾 清洗后文件：{cleaned_path}")
        
        return "\n".join(report)
    
    except FileNotFoundError:
        return f"❌ 文件未找到：{file_path}，请确认路径是否正确"
    except Exception as e:
        return f"❌ 清洗失败：{str(e)}"
    




# 3.5 新增：数据检测 + 修复 + 报告生成函数

def _load_dataframe(file_path: str) -> pd.DataFrame:
    """辅助函数：读取 CSV 返回 DataFrame"""
    return pd.read_csv(file_path, encoding="utf-8")


def detect_issues(file_path: str) -> str:
    """
    扫描 CSV 文件，检测数据质量问题，返回问题清单。
    检测内容包括：缺失值、异常值、重复行、日期格式不规范、无效邮箱、user_id 问题。
    此工具只读不写，不会修改文件。
    """
    try:
        df = _load_dataframe(file_path)
        lines = []
        lines.append(f"📊 文件：{file_path}")
        lines.append(f"📋 总行数：{len(df)}，总列数：{len(df.columns)}")
        lines.append(f"📋 列名：{', '.join(df.columns.tolist())}")
        lines.append("=" * 50)

        # 1. 缺失值检测
        missing_cols = df.columns[df.isnull().any()].tolist()
        if missing_cols:
            lines.append("🔍 缺失值检测：")
            for col in missing_cols:
                count = df[col].isnull().sum()
                lines.append(f"   - {col}：{count} 个缺失值（占比 {count/len(df)*100:.1f}%）")
        else:
            lines.append("✅ 缺失值：未发现")

        # 2. 异常值检测
        lines.append("🔍 异常值检测：")
        if 'age' in df.columns:
            age_outliers = df[(df['age'] < 16) | (df['age'] > 100)].shape[0]
            if age_outliers:
                lines.append(f"   - age：{age_outliers} 个值超出范围 [16, 100]")
            else:
                lines.append("   - age：正常")
        if 'score' in df.columns:
            score_outliers = df[(df['score'] < 0) | (df['score'] > 100)].shape[0]
            if score_outliers:
                lines.append(f"   - score：{score_outliers} 个值超出范围 [0, 100]")
            else:
                lines.append("   - score：正常")

        # 3. 重复行检测
        dup_count = df.duplicated().sum()
        if dup_count:
            lines.append(f"🔁 重复行：发现 {dup_count} 行重复")
        else:
            lines.append("🔁 重复行：未发现")

        # 4. 日期格式检测
        if 'register_date' in df.columns:
            date_pattern = re.compile(r'^\d{4}[-/]\d{2}[-/]\d{2}$')
            non_standard = df['register_date'].dropna().apply(
                lambda x: not bool(date_pattern.match(str(x).strip()))
            ).sum()
            if non_standard:
                lines.append(f"📅 日期格式不规范：{non_standard} 条")
            else:
                lines.append("📅 日期格式：正常")

        # 5. 邮箱格式检测
        if 'email' in df.columns:
            email_pattern = re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
            invalid_emails = df['email'].dropna().apply(
                lambda x: not bool(email_pattern.match(str(x).strip()))
            ).sum()
            if invalid_emails:
                lines.append(f"📧 无效邮箱：{invalid_emails} 条")
            else:
                lines.append("📧 邮箱格式：正常")

        # 6. user_id 检测
        if 'user_id' in df.columns:
            lines.append("🔍 user_id 检测：")
            # 缺失值检测
            user_id_missing = df['user_id'].isnull().sum()
            if user_id_missing:
                lines.append(f"   - 缺失值：{user_id_missing} 个（将用最大 ID+1 递增填充）")
            else:
                lines.append("   - 缺失值：未发现")
            # 重复值检测
            user_id_dup = df['user_id'].duplicated().sum()
            if user_id_dup:
                lines.append(f"   - 重复值：{user_id_dup} 个（将删除重复行）")
            else:
                lines.append("   - 重复值：未发现")
            # 非数字格式检测
            non_numeric = df['user_id'].dropna().apply(
                lambda x: not str(x).strip().isdigit()
            ).sum()
            if non_numeric:
                lines.append(f"   - 非纯数字格式：{non_numeric} 个（将清理为纯数字）")
            else:
                lines.append("   - 格式：纯数字，正常")

        lines.append("=" * 50)
        lines.append("💡 提示：可调用 fix_issues_tool 修复以上问题")
        return "\n".join(lines)

    except FileNotFoundError:
        return f"❌ 文件未找到：{file_path}"
    except Exception as e:
        return f"❌ 检测失败：{str(e)}"


def fix_issues(file_path: str) -> str:
    """
    修复 CSV 文件中的数据质量问题，保存为 _cleaned.csv。
    自动执行：缺失值填充、异常值修正、重复行删除、日期格式统一、邮箱校验、user_id 处理。
    返回修复摘要。
    """
    try:
        df = _load_dataframe(file_path)
        original_rows = len(df)
        report = []

        report.append(f"🔧 开始修复：{file_path}")
        report.append("=" * 50)

        # 1. 缺失值填充
        missing_before = df.isnull().sum().sum()
        if 'age' in df.columns:
            df['age'] = df['age'].fillna(df['age'].median())
        if 'register_date' in df.columns:
            df['register_date'] = df['register_date'].fillna(
                df['register_date'].mode()[0] if not df['register_date'].mode().empty else "未知"
            )
        missing_after = df.isnull().sum().sum()
        report.append(f"🧹 缺失值：{missing_before} → {missing_after}（已填充）")

        # 2. 异常值修正
        if 'age' in df.columns:
            median_age = df['age'].median()
            outlier_age = df[(df['age'] < 16) | (df['age'] > 100)].shape[0]
            df.loc[(df['age'] < 16) | (df['age'] > 100), 'age'] = median_age
            if outlier_age:
                report.append(f"📏 age 异常值：{outlier_age} 个已修正（替换为中位数 {median_age}）")

        if 'score' in df.columns:
            median_score = df['score'].median()
            outlier_score = df[(df['score'] < 0) | (df['score'] > 100)].shape[0]
            df.loc[(df['score'] < 0) | (df['score'] > 100), 'score'] = median_score
            if outlier_score:
                report.append(f"📏 score 异常值：{outlier_score} 个已修正（替换为中位数 {median_score}）")

        # 3. 重复行删除
        dup_count = df.duplicated().sum()
        df = df.drop_duplicates()
        if dup_count:
            report.append(f"🔁 重复行：{dup_count} 行已删除")

        # 4. 日期格式统一
        if 'register_date' in df.columns:
            def clean_date(date_str):
                if pd.isna(date_str):
                    return date_str
                date_str = str(date_str).strip()
                for fmt in ["%Y/%m/%d", "%Y-%m-%d", "%Y%m%d"]:
                    try:
                        return datetime.strptime(date_str, fmt).strftime("%Y-%m-%d")
                    except (ValueError, TypeError):
                        continue
                return date_str
            df['register_date'] = df['register_date'].apply(clean_date)
            report.append("📅 日期格式已统一为 YYYY-MM-DD")

        # 5. 邮箱校验
        if 'email' in df.columns:
            def is_valid_email(email):
                if pd.isna(email) or not isinstance(email, str):
                    return False
                pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
                return re.match(pattern, email.strip()) is not None
            invalid_count = df[~df['email'].apply(is_valid_email)].shape[0]
            df.loc[~df['email'].apply(is_valid_email), 'email'] = 'invalid@example.com'
            if invalid_count:
                report.append(f"📧 无效邮箱：{invalid_count} 条已修正 → invalid@example.com")

        # 6. user_id 处理
        if 'user_id' in df.columns:
            # 6a. 清理非纯数字格式：将 user_id 转为整数，无法转换的设为 NaN
            df['user_id'] = pd.to_numeric(df['user_id'], errors='coerce')
            non_numeric_count = df['user_id'].isnull().sum()
            if non_numeric_count:
                report.append(f"🆔 user_id 非数字格式已清理：{non_numeric_count} 条")

            # 6b. 填充缺失的 user_id：用当前最大 ID+1 递增填充
            user_id_missing = df['user_id'].isnull().sum()
            if user_id_missing:
                max_id = df['user_id'].max()
                if pd.isna(max_id):
                    max_id = 0
                next_id = int(max_id) + 1
                for idx in df[df['user_id'].isnull()].index:
                    df.loc[idx, 'user_id'] = next_id
                    next_id += 1
                report.append(f"🆔 user_id 缺失值已填充：{user_id_missing} 条（从 {int(max_id) + 1} 开始递增）")

            # 6c. 删除 user_id 重复的行（保留第一次出现的）
            user_id_dup = df['user_id'].duplicated().sum()
            if user_id_dup:
                df = df.drop_duplicates(subset='user_id', keep='first')
                report.append(f"🆔 user_id 重复行已删除：{user_id_dup} 行")

        # 7. 保存
        cleaned_path = file_path.replace(".csv", "_cleaned.csv")
        df.to_csv(cleaned_path, index=False, encoding="utf-8-sig")

        report.append("=" * 50)
        report.append(f"✅ 修复完成！")
        report.append(f"📊 原始行数：{original_rows} → 最终行数：{len(df)}（删除 {original_rows - len(df)} 行）")
        report.append(f"💾 保存至：{cleaned_path}")
        report.append("💡 可调用 generate_report_tool 生成详细对比报告")

        return "\n".join(report)

    except FileNotFoundError:
        return f"❌ 文件未找到：{file_path}"
    except Exception as e:
        return f"❌ 修复失败：{str(e)}"


def generate_report(file_path: str) -> str:
    """
    对比原始 CSV 和清洗后的 _cleaned.csv，生成详细的数据质量报告。
    报告包含：数据概览、清洗前后对比、各类问题处理详情。
    """
    try:
        cleaned_path = file_path.replace(".csv", "_cleaned.csv")

        # 读取原始数据
        df_orig = _load_dataframe(file_path)
        # 读取清洗后数据
        try:
            df_clean = _load_dataframe(cleaned_path)
        except FileNotFoundError:
            return f"❌ 未找到清洗后文件 {cleaned_path}，请先运行 fix_issues_tool。"

        lines = []
        lines.append("# 📊 数据质量报告")
        lines.append("")
        lines.append(f"**原始文件**：{file_path}")
        lines.append(f"**清洗后文件**：{cleaned_path}")
        lines.append("")

        # 1. 数据概览
        lines.append("## 一、数据概览")
        lines.append("")
        lines.append(f"| 指标 | 清洗前 | 清洗后 |")
        lines.append(f"|------|--------|--------|")
        lines.append(f"| 行数 | {len(df_orig)} | {len(df_clean)} |")
        lines.append(f"| 列数 | {len(df_orig.columns)} | {len(df_clean.columns)} |")
        lines.append(f"| 删除行数 | - | {len(df_orig) - len(df_clean)} |")
        lines.append("")

        # 2. 缺失值对比
        lines.append("## 二、缺失值处理")
        lines.append("")
        missing_orig = df_orig.isnull().sum().sum()
        missing_clean = df_clean.isnull().sum().sum()
        lines.append(f"- 清洗前缺失值总数：**{missing_orig}**")
        lines.append(f"- 清洗后缺失值总数：**{missing_clean}**")
        lines.append(f"- 已填充：**{missing_orig - missing_clean}** 个")
        lines.append("")

        # 3. 重复行
        lines.append("## 三、重复行处理")
        lines.append("")
        dup_orig = df_orig.duplicated().sum()
        dup_clean = df_clean.duplicated().sum()
        lines.append(f"- 清洗前重复行：**{dup_orig}**")
        lines.append(f"- 清洗后重复行：**{dup_clean}**")
        lines.append(f"- 已删除：**{dup_orig - dup_clean}** 行")
        lines.append("")

        # 4. 异常值
        lines.append("## 四、异常值处理")
        lines.append("")
        age_out = 0
        score_out = 0
        if 'age' in df_orig.columns:
            age_out = df_orig[(df_orig['age'] < 16) | (df_orig['age'] > 100)].shape[0]
            lines.append(f"- age 列异常值（<16 或 >100）：清洗前 **{age_out}** 个，已修正")
        if 'score' in df_orig.columns:
            score_out = df_orig[(df_orig['score'] < 0) | (df_orig['score'] > 100)].shape[0]
            lines.append(f"- score 列异常值（<0 或 >100）：清洗前 **{score_out}** 个，已修正")
        lines.append("")

        # 5. 日期格式
        lines.append("## 五、日期格式处理")
        lines.append("")
        if 'register_date' in df_orig.columns:
            date_pattern = re.compile(r'^\d{4}-\d{2}-\d{2}$')
            clean_dates = df_clean['register_date'].dropna().apply(
                lambda x: bool(date_pattern.match(str(x).strip()))
            ).sum()
            total_dates = df_clean['register_date'].notna().sum()
            lines.append(f"- 清洗后日期格式统一为 YYYY-MM-DD")
            lines.append(f"- 共 {total_dates} 条日期记录，{clean_dates} 条格式正确")
        lines.append("")

        # 6. 邮箱格式
        lines.append("## 六、邮箱格式处理")
        lines.append("")
        invalid_orig = 0
        if 'email' in df_orig.columns:
            email_pattern = re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
            invalid_orig = df_orig['email'].dropna().apply(
                lambda x: not bool(email_pattern.match(str(x).strip()))
            ).sum()
            invalid_clean = df_clean['email'].dropna().apply(
                lambda x: not bool(email_pattern.match(str(x).strip()))
            ).sum()
            lines.append(f"- 清洗前无效邮箱：**{invalid_orig}** 个")
            lines.append(f"- 清洗后无效邮箱：**{invalid_clean}** 个（已替换为 invalid@example.com）")
        lines.append("")

        # 7. user_id 处理
        lines.append("## 七、user_id 处理")
        lines.append("")
        user_id_missing = 0
        user_id_dup = 0
        user_id_non_numeric = 0
        if 'user_id' in df_orig.columns:
            # 缺失值统计
            user_id_missing = df_orig['user_id'].isnull().sum()
            lines.append(f"- 清洗前缺失 user_id：**{user_id_missing}** 个")
            # 重复值统计
            user_id_dup = df_orig['user_id'].duplicated().sum()
            lines.append(f"- 清洗前重复 user_id：**{user_id_dup}** 个")
            # 非数字格式统计
            user_id_non_numeric = df_orig['user_id'].dropna().apply(
                lambda x: not str(x).strip().isdigit()
            ).sum()
            if user_id_non_numeric:
                lines.append(f"- 清洗前非纯数字格式：**{user_id_non_numeric}** 个")
            # 清洗后检查
            user_id_missing_clean = df_clean['user_id'].isnull().sum()
            user_id_dup_clean = df_clean['user_id'].duplicated().sum()
            lines.append(f"- 清洗后缺失 user_id：**{user_id_missing_clean}** 个")
            lines.append(f"- 清洗后重复 user_id：**{user_id_dup_clean}** 个")
        else:
            lines.append("✅ 数据中无 user_id 列")
        lines.append("")

        # 8. 总结
        lines.append("## 八、总结")
        lines.append("")
        total_issues = missing_orig + dup_orig + age_out + score_out + invalid_orig + user_id_missing + user_id_dup + user_id_non_numeric
        lines.append(f"- 共发现并处理了 **{total_issues}** 个数据质量问题")
        lines.append(f"- 数据行数从 **{len(df_orig)}** 减少到 **{len(df_clean)}**")
        lines.append(f"- 清洗后数据已保存至：`{cleaned_path}`")

        return "\n".join(lines)

    except FileNotFoundError:
        return f"❌ 文件未找到：{file_path}"
    except Exception as e:
        return f"❌ 生成报告失败：{str(e)}"


# 4. CrewAI 工具包装（@tool 装饰器）
from crewai.tools import tool


@tool("GetWeather")
def get_weather_tool(city: str) -> str:
    """
    获取指定城市的实时天气信息。
    接收城市名称（建议使用英文或拼音，如 'Beijing'），返回温度、湿度、天气描述等。
    """
    return get_weather(city)


@tool("GetHistory")
def get_history_tool(limit: int = 10) -> str:
    """
    获取最近查询的城市历史记录。
    接收一个可选的 limit 参数（默认 10），返回最近查询的城市列表。
    """
    return get_history(limit)



@tool
def clean_data_tool(file_path: str) -> str:
    """读取CSV文件，执行数据清洗，返回清洗报告。"""
    return clean_data(file_path)


@tool("DetectIssues")
def detect_issues_tool(file_path: str) -> str:
    """扫描 CSV 文件，检测数据质量问题（缺失值、异常值、重复行、日期格式、邮箱格式、user_id），只读不写。"""
    return detect_issues(file_path)


@tool("FixIssues")
def fix_issues_tool(file_path: str) -> str:
    """修复 CSV 文件中的数据质量问题：缺失值填充、异常值修正、重复行删除、日期格式统一、邮箱校验、user_id 处理，保存为 _cleaned.csv。"""
    return fix_issues(file_path)


@tool("GenerateReport")
def generate_report_tool(file_path: str) -> str:
    """对比原始 CSV 和清洗后的 _cleaned.csv，生成详细的数据质量报告。"""
    return generate_report(file_path)


def benchmark_performance(file_path: str = "dirty_data.csv") -> str:
    """性能测试：测试数据清洗各阶段的执行时间"""
    import time

    report = []
    report.append("=== 性能测试报告 ===")
    report.append(f"数据文件：{file_path}")
    report.append("")

    # 测试 detect_issues
    start = time.perf_counter()
    detect_issues(file_path)
    detect_time = time.perf_counter() - start

    # 测试 fix_issues
    start = time.perf_counter()
    fix_issues(file_path)
    fix_time = time.perf_counter() - start

    # 测试 generate_report
    start = time.perf_counter()
    generate_report(file_path)
    report_time = time.perf_counter() - start

    total_time = detect_time + fix_time + report_time

    report.append(f"detect_issues:   {detect_time:.3f}s")
    report.append(f"fix_issues:      {fix_time:.3f}s")
    report.append(f"generate_report: {report_time:.3f}s")
    report.append(f"总计:            {total_time:.3f}s")

    return "\n".join(report)


@tool("BenchmarkPerformance")
def benchmark_performance_tool(file_path: str = "dirty_data.csv") -> str:
    """性能测试工具：测试数据清洗各阶段的执行时间（detect/fix/report）。"""
    return benchmark_performance(file_path)


# ============================================================
# 5. 新增：智能数据清洗工具（基于 type_infer + missing_imputation）
# ============================================================

def _clean_dirty_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    清理数据中的异常字符串值（如 "ERROR"），将它们替换为 NaN。
    注意：保留 "UNKNOWN" 作为有效的分类值。
    """
    df = df.copy()
    
    # 只清理真正的异常值（ERROR），保留 UNKNOWN
    dirty_values = {"ERROR", "error", "N/A", "n/a", "NULL", "null", ""}
    
    for col in df.columns:
        # 对每一列，将异常值替换为 NaN
        df[col] = df[col].apply(lambda x: np.nan if str(x).strip() in dirty_values else x)
    
    return df


def generate_smart_report(file_path: str) -> str:
    """
    用新的智能工具生成数据质量报告。
    对比原始数据和智能填充后的数据，生成 Markdown 格式报告。
    """
    try:
        # 1. 读取原始数据
        df_orig = pd.read_csv(file_path)
        
        # 1.5 清理异常值（ERROR、UNKNOWN 等）
        df_orig = _clean_dirty_values(df_orig)
        
        # 2. 智能填充缺失值
        df_filled = impute_dataframe(df_orig.copy())
        
        # 3. 分析数据类型
        analysis_orig = analyze_dataframe(df_orig)
        
        # 4. 生成报告
        lines = []
        lines.append("# 📊 智能数据清洗报告")
        lines.append("")
        lines.append(f"**文件**：{file_path}")
        lines.append("")
        
        # 4.1 数据概览
        lines.append("## 一、数据概览")
        lines.append("")
        lines.append(f"- **总行数**：{len(df_orig)}")
        lines.append(f"- **总列数**：{len(df_orig.columns)}")
        lines.append(f"- **列名**：{', '.join(df_orig.columns.tolist())}")
        lines.append("")
        
        # 4.2 缺失值统计
        lines.append("## 二、缺失值统计")
        lines.append("")
        missing_total = df_orig.isnull().sum().sum()
        lines.append(f"- **缺失值总数**：{missing_total}")
        lines.append("")
        
        missing_cols = df_orig.columns[df_orig.isnull().any()].tolist()
        if missing_cols:
            lines.append("### 各列缺失情况：")
            lines.append("")
            lines.append("| 列名 | 类型 | 缺失数 | 缺失比例 | 填充策略 |")
            lines.append("|------|------|--------|----------|----------|")
            for col in missing_cols:
                col_type = analysis_orig[col]["type"]
                missing_count = analysis_orig[col]["missing_count"]
                missing_pct = analysis_orig[col]["missing_pct"]
                
                # 判断填充策略
                if col_type == "datetime":
                    strategy = "前向填充"
                elif col_type in ("continuous", "discrete"):
                    if missing_pct < 30:
                        strategy = "KNN/线性插值"
                    else:
                        strategy = "中位数填充"
                elif col_type == "categorical":
                    strategy = "众数填充"
                else:
                    strategy = "标记为缺失"
                
                lines.append(f"| {col} | {col_type} | {missing_count} | {missing_pct}% | {strategy} |")
            lines.append("")
        
        # 4.3 数据类型分析
        lines.append("## 三、数据类型分析")
        lines.append("")
        lines.append("| 列名 | 推断类型 | 唯一值比例 | 说明 |")
        lines.append("|------|----------|------------|------|")
        for col_name, info in analysis_orig.items():
            col_type = info["type"]
            unique_ratio = info["unique_ratio"]
            
            # 根据类型给出说明
            if col_type == "id":
                desc = "标识符"
            elif col_type == "email":
                desc = "邮箱地址"
            elif col_type == "datetime":
                desc = "日期时间"
            elif col_type == "boolean":
                desc = "布尔值"
            elif col_type == "continuous":
                desc = "连续数值"
            elif col_type == "discrete":
                desc = "离散数值"
            elif col_type == "categorical":
                desc = "分类"
            elif col_type == "text":
                desc = "自由文本"
            else:
                desc = "未知"
            
            lines.append(f"| {col_name} | {col_type} | {unique_ratio} | {desc} |")
        lines.append("")
        
        # 4.4 数据质量改进
        lines.append("## 四、数据质量改进")
        lines.append("")
        lines.append(f"- **填充前缺失值**：{missing_total} 个")
        lines.append(f"- **填充后缺失值**：{df_filled.isnull().sum().sum()} 个")
        lines.append(f"- **已填充**：{missing_total - df_filled.isnull().sum().sum()} 个")
        lines.append("")
        
        # 4.5 保存结果
        output_path = file_path.replace(".csv", "_smart_filled.csv")
        df_filled.to_csv(output_path, index=False, encoding="utf-8")
        lines.append(f"💾 **填充后数据已保存至**：`{output_path}`")
        lines.append("")
        
        lines.append("=" * 50)
        lines.append("✅ 报告生成完成！")
        
        return "\n".join(lines)
    
    except FileNotFoundError:
        return f"❌ 文件未找到：{file_path}"
    except Exception as e:
        return f"❌ 生成报告失败：{str(e)}"


# 原始函数（供直接调用）
def analyze_data_type_func(file_path: str) -> str:
    """分析CSV文件每列的数据类型，返回详细的类型分析报告。"""
    try:
        df = pd.read_csv(file_path)
        return print_analysis(df)
    except FileNotFoundError:
        return f"❌ 文件未找到：{file_path}"
    except Exception as e:
        return f"❌ 分析失败：{str(e)}"


def smart_impute_func(file_path: str) -> str:
    """智能填充CSV文件的缺失值，自动选择最佳填充方法（KNN、线性插值、中位数、众数等）。"""
    try:
        df = pd.read_csv(file_path)
        
        # 清理异常值（ERROR、UNKNOWN 等）
        df = _clean_dirty_values(df)
        
        original_missing = df.isnull().sum().sum()
        
        df_filled = impute_dataframe(df)
        
        filled_count = original_missing - df_filled.isnull().sum().sum()
        output_path = file_path.replace(".csv", "_smart_filled.csv")
        df_filled.to_csv(output_path, index=False, encoding="utf-8")
        
        return f"✅ 智能填充完成！\n📊 已填充 {filled_count} 个缺失值\n💾 保存至：{output_path}"
    
    except FileNotFoundError:
        return f"❌ 文件未找到：{file_path}"
    except Exception as e:
        return f"❌ 填充失败：{str(e)}"


# ============================================================
# 6. 新增：异常值检测工具包装
# ============================================================

def detect_outliers_func(file_path: str, columns: str = "") -> str:
    """检测CSV文件中的异常值，自动选择IQR或Z-score方法。"""
    try:
        df = pd.read_csv(file_path)
        
        # 如果指定了列，用逗号分隔
        col_list = [c.strip() for c in columns.split(",") if c.strip()] if columns else None
        
        results = detect_outliers_dataframe(df, columns=col_list)
        
        if not results:
            return "✅ 未发现异常值"
        
        # 生成简要报告
        lines = []
        lines.append("📊 异常值检测结果：")
        lines.append("")
        for col, info in results.items():
            lines.append(f"  {col}: {info['outlier_count']} 个异常值 ({info['stats'].get('outlier_pct', 0)}%)")
        
        return "\n".join(lines)
    
    except Exception as e:
        return f"❌ 检测失败：{str(e)}"


def handle_outliers_func(file_path: str, strategy: str = "clip") -> str:
    """处理CSV文件中的异常值，保存为 _outlier_handled.csv。"""
    try:
        df = pd.read_csv(file_path)
        
        # 检测所有数值列的异常值
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        results = detect_outliers_dataframe(df, columns=numeric_cols)
        
        handled_count = 0
        for col, info in results.items():
            if info["outlier_count"] > 0:
                outliers_mask = df[col].isin(df.loc[info["outliers"], col])
                df[col] = handle_outliers(df[col], outliers_mask, strategy=strategy)
                handled_count += info["outlier_count"]
        
        output_path = file_path.replace(".csv", "_outlier_handled.csv")
        df.to_csv(output_path, index=False, encoding="utf-8")
        
        return f"✅ 异常值处理完成！\n📊 已处理 {handled_count} 个异常值\n💾 保存至：{output_path}"
    
    except Exception as e:
        return f"❌ 处理失败：{str(e)}"


def generate_outlier_report_func(file_path: str) -> str:
    """生成CSV文件的异常值检测报告。"""
    try:
        df = pd.read_csv(file_path)
        return generate_outlier_report(df)
    except Exception as e:
        return f"❌ 生成报告失败：{str(e)}"


# CrewAI 工具包装
detect_outliers_tool = tool("DetectOutliers")(detect_outliers_func)
handle_outliers_tool = tool("HandleOutliers")(handle_outliers_func)
generate_outlier_report_tool = tool("GenerateOutlierReport")(generate_outlier_report_func)

# 智能数据清洗工具包装
analyze_data_type_tool = tool("AnalyzeDataType")(analyze_data_type_func)
smart_impute_tool = tool("SmartImpute")(smart_impute_func)
generate_smart_report_tool = tool("GenerateSmartReport")(generate_smart_report)
