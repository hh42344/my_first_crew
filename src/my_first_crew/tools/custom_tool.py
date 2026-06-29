import json
import urllib.request
import urllib.error
import urllib.parse
from typing import Type
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
import pandas as pd
import re
from datetime import datetime

# ============================================================
# 1. 示例工具（保留供参考）
# ============================================================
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


# 2. 天气工具（从 weather_server.py 移植）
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