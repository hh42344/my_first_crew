import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# 设置随机种子让每次生成的数据一致
np.random.seed(2026)

# 生成100条有问题的数据
n = 100

# 原始干净数据
user_ids = list(range(1, n + 1))
names = ["张伟", "王芳", "李娜", "赵敏", "陈静", "刘洋", "杨洋", "黄海", "吴迪", "周洁"] * 10
cities = ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "南京", "重庆", "西安"] * 10

# 模拟真实数据中的噪声
# 1. 年龄：有些异常值（-5, 999），有些缺失
ages = np.random.randint(18, 60, n).astype(float)
ages[5] = -5           # 异常值
ages[12] = 999         # 异常值
ages[23] = None        # 缺失值
ages[34] = None        # 缺失值
ages[56] = 15          # 偏小的正常值
ages[78] = 150         # 异常值

# 2. 注册日期：有些格式不统一，有些缺失
dates = []
for i in range(n):
    if i % 7 == 0:
        dates.append("2024/01/15")      # 格式不同
    elif i % 13 == 0:
        dates.append(None)               # 缺失
    else:
        dates.append((datetime(2024, 1, 1) + timedelta(days=np.random.randint(0, 365))).strftime("%Y-%m-%d"))

# 3. 邮箱：有些格式错误，有些重复
emails = []
for i in range(n):
    if i % 11 == 0:
        emails.append("invalid-email")      # 格式错误
    elif i % 17 == 0:
        emails.append("missing@domain")      # 格式错误
    else:
        emails.append(f"user{i}@example.com")

# 4. 引入一些重复行
df = pd.DataFrame({
    "user_id": user_ids,
    "name": names,
    "age": ages,
    "city": cities,
    "register_date": dates,
    "email": emails
})

# 再添加几行完全重复的数据（直接追加并打乱）
duplicate_rows = df.sample(n=5, random_state=2026).copy()
# 在重复行中再掺入一点变异，增加清洗的复杂度
duplicate_rows["user_id"] = duplicate_rows["user_id"] + 1000
df = pd.concat([df, duplicate_rows], ignore_index=True)

# 再添加一个 'score' 列，部分为负数或大于100的异常值
df['score'] = np.random.randint(30, 95, len(df))
df.loc[3, 'score'] = -10
df.loc[17, 'score'] = 200
df.loc[29, 'score'] = 999

# 打乱行顺序
df = df.sample(frac=1, random_state=2026).reset_index(drop=True)

# 保存为CSV
df.to_csv("dirty_data.csv", index=False, encoding="utf-8")

print("✅ 已生成 dirty_data.csv，包含以下问题：")
print("-" * 40)
print("1. 缺失值：年龄（3处）、注册日期（约7处）")
print("2. 异常值：年龄为负数、999、150；评分为负数、200、999")
print("3. 重复行（含一种带 user_id 变异的重复行）")
print("4. 日期格式不统一（部分为 YYYY/MM/DD，部分缺失）")
print("5. 邮箱格式错误（部分为无效格式）")
print(f"📊 总行数：{len(df)}（含重复行）")