# MyFirstCrew — 基于 CrewAI 的智能数据清洗系统

本项目基于 [crewAI](https://crewai.com) 框架，构建了一个多智能体协作系统，支持**实时天气查询**和**CSV 数据自动清洗**两大功能。

---

## ✨ 功能特性

### 🌤 天气查询
- 查询任意城市的实时天气信息（温度、湿度、风速、气压等）
- 自动记录最近查询的城市历史

### 🧹 数据清洗
- **缺失值处理**：年龄用中位数填充，日期用众数填充
- **异常值修正**：年龄限制 16-100 岁，评分限制 0-100 分
- **重复行删除**：自动检测并移除完全重复的行
- **日期格式统一**：将多种日期格式转换为 `YYYY-MM-DD`
- **邮箱格式校验**：自动识别并修正无效邮箱
- **user_id 处理**：非数字格式清理、缺失值递增填充、重复值去重
- 提供三阶段工作流：`detect_issues`（检测）→ `fix_issues`（修复）→ `generate_report`（报告）
- 清洗结果保存为 `*_cleaned.csv` 文件

### ⚡ 性能测试
- 使用 `benchmark_performance()` 函数测试数据清洗各阶段的执行时间
- 输出 `detect_issues`、`fix_issues`、`generate_report` 的耗时统计

---

## 📦 安装

### 环境要求
- Python >=3.10, <3.14
- [UV](https://docs.astral.sh/uv/) 包管理工具

### 安装步骤

```bash
# 1. 安装 uv（如果没有安装）
pip install uv

# 2. 进入项目目录
cd my_first_crew

# 3. 安装依赖
uv sync
```

### 配置环境变量

在项目根目录创建 `.env` 文件：

```env
OPENAI_API_KEY=your-api-key-here
```

如果使用本地模型（如 Ollama），可以设置：

```env
OPENAI_API_KEY=ollama
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_MODEL_NAME=llama3
```

---

## 🚀 快速开始

### 1. 生成测试用脏数据

```bash
.venv\Scripts\python tests\dirty_data.py
```

这会在项目根目录生成 `dirty_data.csv`，包含 100+ 行含有缺失值、异常值、重复行等问题的数据。

### 2. 运行数据清洗

```bash
crewai run
```

或者：

```bash
.venv\Scripts\python -m my_first_crew.main
```

AI 智能体将自动完成数据清洗，并生成清洗报告（`report.md`）和清洗后的文件（`dirty_data_cleaned.csv`）。

---

## 📁 项目结构

```
my_first_crew/
├── src/my_first_crew/
│   ├── config/
│   │   ├── agents.yaml          # 智能体定义
│   │   └── tasks.yaml           # 任务定义
│   ├── tools/
│   │   ├── __init__.py
│   │   └── custom_tool.py       # 自定义工具（天气查询、数据清洗）
│   ├── crew.py                  # 智能体编排
│   └── main.py                  # 入口文件
├── tests/
│   └── dirty_data.py            # 脏数据生成脚本
├── knowledge/                   # 知识库
├── .env                         # 环境变量配置
├── pyproject.toml               # 项目配置与依赖
└── dirty_data.csv               # 生成的测试数据
```

---

## ⚙️ 自定义配置

### 修改智能体角色

编辑 `src/my_first_crew/config/agents.yaml` 可以修改智能体的角色、目标和背景故事。

### 修改清洗逻辑

编辑 `src/my_first_crew/tools/custom_tool.py` 中的以下函数可以自定义数据清洗规则：

| 函数 | 功能 | 说明 |
|------|------|------|
| `detect_issues()` | 检测数据问题 | 只读扫描，不修改文件 |
| `fix_issues()` | 修复数据问题 | 执行修复并保存为 `_cleaned.csv` |
| `generate_report()` | 生成对比报告 | 对比原始文件和清洗后文件 |
| `clean_data()` | 一键清洗（旧版） | 合并检测+修复的简化版 |

### 修改输入文件

编辑 `src/my_first_crew/main.py` 中的 `file_path` 参数可以指定要清洗的 CSV 文件路径。

---

## 📊 数据清洗效果

清洗前 `dirty_data.csv` 包含的典型问题：

| 问题类型 | 示例 |
|---------|------|
| 缺失值 | 年龄为空、日期为空 |
| 异常值 | 年龄 = -5 或 999，评分 = -10 或 200 |
| 重复行 | 完全重复的数据行 |
| 格式不统一 | 日期有 `2024/01/15` 和 `2024-01-15` |
| 邮箱错误 | `invalid-email`、`missing@domain` |

清洗后这些问题将被自动修复，并生成详细的清洗报告。

---

## 📚 学习资源

- [CrewAI 官方文档](https://docs.crewai.com)
- [CrewAI GitHub](https://github.com/joaomdmoura/crewai)
- [CrewAI Discord](https://discord.com/invite/X4JWnZnxPb)