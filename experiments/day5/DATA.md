# 校园社群数据说明书

数据由 scripts/gen_data.py 合成，种子 20260101。使用 UTF-8 CSV，首行为字段名。第 3 天已逐表比对重新生成的副本。复核依据见 [数据统计](../day3/stats.json) 和 [噪声实验](../day4/results.json)。

| 文件与行数 | 字段、类型及用途 |
|---|---|
| users.csv · 320 | user_id 为唯一字符串编号。age 为 17–26 岁整数，dept 为院系，device 为 android、ios 或 web。group_id 为 0–3 的模拟偏好组，signup_day 为 1–120 的注册日序号。 |
| items.csv · 60 | item_id 为唯一字符串编号。title 为标题，category 为类别，owner_id 关联用户。created_ts 为生成器给出的 0–20160 整数，未指定实际日期原点。 |
| D1 interactions.csv · 5290 | user_id、item_id 联合唯一。ts 为年月日时分秒，hour 为 0–23，device 为设备，action 为 click 或 collect，dwell_sec 为停留秒数，is_noise 为 0/1 随机标记。 |
| D2 texts.csv · 900 | text_id 唯一，text 为正文，label 为 normal、ad、abuse、privacy，依次有 400、190、170、140 条。label_source 为 groupA 或 groupB。文本表独立于帖子表。 |
| D3 social.csv · 971 | src、dst 都关联用户。每条无向边存一次，weight 为 0.3–1.0 浮点权重。训练时双向填入 W，不含自环。 |
| D4 context.csv · 5290 | user_id、item_id、hour、device 与 D1 逐行相同。is_weekend 实际表示 hour ≥ 18，若需周末特征应从 ts 计算。 |

## 如何使用

1. D1 中点击与收藏均记为 1，无记录记为 0。320 × 60 矩阵密度为 27.55%。聚类对每个用户行做 L2 归一化。推荐训练按用户留出约 20% 的交互，少于两条时全部放入训练集。训练交互小于 3 条视为冷启动。
2. D2 使用字符计数和整数标签。121 种正文中有 49 种对应多个标签。按正文分组切分可避免同一句话出现在两侧。不要按行号将消息与帖子强行关联。
3. D3 平均每人 6.07 位好友，不存在孤立用户。群组影响生成的交友概率，合成数据上的结果不能直接外推到真实校园。
4. 六表无空白单元格和整行重复。基线保留原始行。264 条交互打了随机标记，生成器没有改变行为。76 条文本替换了类别模板却保留原标签，模板与标签一致率 91.56%，κ 约 0.8798。现有表无法计算真实双人标注一致性。

在仓库根目录运行 experiments/day3/analyze.py 与 experiments/day4/noise.py 可复核说明书统计。生成副本时指定独立目录，避免改动项目的 data。

~~~powershell
.\.venv\Scripts\python.exe -B scripts/gen_data.py --seed 20260101 --out (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
~~~
