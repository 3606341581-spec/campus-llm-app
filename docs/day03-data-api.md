# 第三天 · 数据结构与接口校验

2026 年 12 月 18 日 · 后端组 · 基于 `5574c05`，接口改动 `e8a3c52`，回归测试 `76e6ebe`

本次解决两类问题。原来的接口允许直接用负数切片，查询数量不符合预期。发布和登录接收任意字典，遇到类型不合适的值可能在字符串处理或集合查找时出错。现在先检查请求，再进入业务逻辑。数据集和算法实现保持原样。

## 1. 数据表与关联方式

当前服务把 CSV 加载进内存。下表中的主键和关联指程序使用的逻辑约束，CSV 本身不会执行数据库约束。读取时字段均为字符串，下游按用途转换数值。

| 文件与实测行数 | 标识与关联 | 其余字段及含义 |
| --- | --- | --- |
| users.csv · 320 | user_id 唯一，如 u0001 | age 年龄，dept 院系，device 设备，group_id 分组，signup_day 注册日序号 |
| items.csv · 60 | item_id 唯一，owner_id 对应用户 | title 标题，category 分类，created_ts 为生成脚本中的整数时间标记 |
| interactions.csv · 5290 | user_id 与 item_id 指向用户和内容。本批数据中二者组合唯一 | ts 交互时间，hour 小时，device 设备，action 为 click 或 collect，dwell_sec 停留秒数，is_noise 标记误点 |
| context.csv · 5290 | 与交互表逐行对应，核对 user_id、item_id、hour、device | is_weekend 实际表示小时是否大于等于 18 |
| social.csv · 971 | src、dst 均指向用户 | weight 表示关系权重。服务加载后将权重写入对称矩阵 |
| texts.csv · 900 | text_id 唯一，独立于线上审核记录 | text 文本，label 类别，label_source 标注来源 |

**字段名与实际含义。** [生成脚本](../scripts/gen_data.py)用小时数计算 `is_weekend`，没有判断星期。使用当前数据时应将其解释为晚间标记。若要分析周末行为，应从 ts 另算星期，并与算法组确认新字段名。后续允许用户多次交互时，应增加事件编号，避免仅靠用户和内容关联多条事件。

## 2. 服务运行时的结构

- **用户与内容。** 登录和推荐共用用户编号集合。交互矩阵 R 的行对应用户，列对应内容，当前维度为 320 × 60。误点标记仍保留在 CSV 中，建矩阵时未剔除。
- **审核记录。** 每次审核完成后向内存列表追加 text、label、confidence、evidence。published 只出现在发布响应。当前没有独立帖子表或持久化审核表，无法按发布用户追溯。非法请求在调用审核前返回。
- **推荐缓存。** 键由去除首尾空格后的用户编号与 k 拼接，例如 `u0218:10`。值为含 item_id、title、category、score、reason 的列表。服务重启后缓存和审核记录会清空。

## 3. 接口变更与原因

以下规则取代[第二天基线文档](day02-architecture-api.md)中的对应边界行为。页面原有选项和成功响应字段不变。

| 接口 | 规则 | 失败时的结果 |
| --- | --- | --- |
| POST /api/login | user_id 必须是字符串，去除首尾空格后非空 | 缺失、类型错误或空白返回 422，未知用户返回 404 |
| POST /api/publish | text 必须是字符串，去除首尾空格后至少 4 个字符 | 缺失、类型错误或 JSON 损坏返回 422，短文本沿用 400 |
| GET /api/recommend | user_id 使用同样的编号检查。k 默认 10，允许 1 至当前内容总数 | 越界或无法解析为整数返回 422，不新增缓存 |
| GET /api/audit | limit 默认 20，本次选定范围为 1 至 100，页面仍取 15 | 0、负数、超过上限和非整数返回 422 |
| GET /api/stats | 无参数 | 保留原有统计字段 |

推荐数量上限取内容总数，因为单次列表无法提供更多不同内容。审核上限 100 是本次为控制单次响应规模设定的项目参数。校验失败统一返回字符串 detail，页面可直接显示提示。例如请求 `/api/audit?limit=0` 会返回 HTTP 422 和 `{"detail":"limit 必须是 1 到 100 之间的整数"}`。正常提交后被审核拦截仍返回 HTTP 200 和 published=false。

## 4. 复测方法与结果

在项目根目录激活虚拟环境，安装项目依赖后执行下面两行。httpx 为 TestClient 的测试依赖，不影响原有服务启动。

```bash
python -m pip install httpx
python -m unittest discover -s tests -p "test_api.py" -v
```

本次在 Python 3.12、FastAPI 0.141.1、Pydantic 2.13.4、httpx 0.28.1 环境运行[测试文件](../tests/test_api.py)。离线 mock 不访问模型服务，5 组全部通过。测试环境提示 TestClient 对 httpx 的兼容方式将弃用，本次未影响结果。

| 复测点 | 变更前 | 变更后 |
| --- | --- | --- |
| u0218 请求 k=-1 | 200，返回 4 条 | 422 |
| u0218 请求 k=0 | 200，返回空列表 | 422 |
| 已有记录时请求 limit=0 | 200，返回全部记录 | 422 |
| 正常与广告文本 | 允许正常文本并拦截命中广告词的文本 | 保持原行为 |

前值来自[第二天复测](day02-backend-review.md)。本次还检查了非法发布不增加审核次数和记录、无效推荐不写缓存，以及默认 k 与显式 k=10 复用同一缓存。测试未覆盖真实模型、推荐质量与多用户并发。候选过滤方向、证据截取和解析失败放行仍按后续计划处理。

## 附录 · 数据核对

在仓库根目录运行下段 Python。使用当前固定 CSV，不做随机抽样。生成脚本的默认种子为 20260101，本次没有重新生成数据。下列检查均通过，按上表顺序输出 `320 60 5290 5290 971 900`。

```python
from pathlib import Path
import csv

def read(name):
    with (Path("data") / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

users, items, logs, ctx, edges, texts = map(
    read, ["users", "items", "interactions", "context", "social", "texts"])
def unique(rows, field):
    keys = {r[field] for r in rows}
    assert len(keys) == len(rows) and "" not in keys
    return keys

u = unique(users, "user_id")
i = unique(items, "item_id")
unique(texts, "text_id")
assert all(r["owner_id"] in u for r in items)
assert all(r["src"] in u and r["dst"] in u for r in edges)
assert len(logs) == len(ctx)
assert len({(r["user_id"], r["item_id"]) for r in logs}) == len(logs)
for a, b in zip(logs, ctx):
    assert a["user_id"] in u and a["item_id"] in i
    assert all(a[k] == b[k] for k in ("user_id", "item_id", "hour", "device"))
    assert int(b["is_weekend"]) == int(int(a["hour"]) >= 18)
print(len(u), len(i), len(logs), len(ctx), len(edges), len(texts))
```
