# 后端缺陷复现与验收记录

2026 年 12 月 17 日 · 后端组 · 测试版本 `backend@d5a445e`

优先处理审核解析失败后误放行，以及推荐候选筛选方向错误。前者影响发布决定，后者会让用户一直看到已交互的内容。下面将实测结果、源码依据和计划中的验收标准分开记录。此次未修改业务代码。

## 1. 复测条件

沿用[首日基线](day01-baseline.md)的 Python 3.13.9 环境与原始 CSV。显式指定 mock，在独立进程中向 FastAPI 发送 ASGI 请求，经过路由和参数校验，不启动网络服务。测试不写入正在运行的网站。输入固定，无随机抽样，未重新生成数据，随机种子不适用。

对照请求均符合当前约定。首页返回 200，登录 u0001 返回用户0001，登录 u9999 返回 404，发布“你好”返回 400，推荐参数 k=x 返回 422。

## 2. 已复现的功能问题

### A. 审核解析失败后放行

- **复现。** 为当前进程的 `chat()` 临时指定返回值 `invalid`，提交“代写论文加微信”。这一步模拟格式异常，测试完即恢复。
- **实测。** 只调用 1 次，HTTP 200，返回 `label=normal`、`confidence=0.0`、`published=true`。故障发生时，广告被当成正常内容。
- **依据。** [moderate()](../ml/llm_client.py#L89-L102) 解析失败后直接填入 normal。[publish()](../app/main.py#L57-L65) 依据标签决定是否允许发布。网络异常时已有的离线降级没有覆盖这个分支。
- **验收。** 分别模拟首次异常后成功、连续异常和字段缺失。记录实际调用次数，检查有限重试和本地规则降级是否生效。无法形成有效结果时不得直接判为正常。

### B. 推荐只选出已经交互的内容

- **复现。** 请求 `/api/recommend?user_id=u0218&k=10`，将返回编号与 `data/interactions.csv` 中该用户的记录取交集。
- **实测。** 用户在 60 条内容中仅交互过 5 条。接口返回 27、57、42、30、60，5 条全部命中历史记录。另有 55 条未交互内容，排除了候选不足的解释。
- **依据。** [build_matrix()](../ml/data.py#L21-L29) 将有交互的位置赋值为 1。[recommend()](../app/main.py#L76-L80) 注释要求保留未读候选，实际条件为 `R[i, j] > 0`。
- **验收。** 清空缓存后，u0218 应取得 10 条未交互内容，历史交集为 0。对已经交互过全部内容的 u0001，单独验证空结果提示或明确约定的兜底策略。

### C. 审核标签正确，证据却偏离触发词

- **复现。** 发送“今晚七点去图书馆自习，有人一起吗？另接代写，联系微信”。
- **实测。** 标签为 ad，发布被拦截，证据却是“今晚七点去图书馆自习，有”。
- **依据。** [extract_evidence()](../ml/llm_client.py#L40-L48) 固定截取前 12 个字符，且 `moderate()` 会覆盖原有证据。
- **验收。** 把广告词分别放在开头、中间和末尾。检查证据既是原文连续片段，又包含“代写”或“微信”等实际判定依据。仅验证子串存在无法发现本例。

### D. 离线规则漏判辱骂

- **实测。** 输入“你就是个傻逼”，得到 `normal` 和 `published=true`。
- **依据。** [离线规则](../ml/llm_client.py#L74-L86) 未覆盖该用语。常规 mock 响应固定输出 0.62，不能据此判断规则可靠程度。
- **验收。** 对照辱骂样例、普通聊天和包含歧义词的正常句子，同时检查漏判和误判。离线规则与真实模型分开报告。

### E. 数量参数接受零和负数

| 请求条件 | 实际响应 | 源码解释 |
| --- | --- | --- |
| u0218，k=0 | 200，空列表 | `[:0]` 取得空列表 |
| u0218，k=-1 | 200，4 条 | `[:-1]` 从 5 条中排除了最后一条 |
| 已有 3 条审核记录，limit=0 | 200，3 条 | `[-0:]` 等价于 `[0:]` |
| 同一批记录，limit=2 | 200，2 条 | 正值对照符合预期 |

[推荐接口](../app/main.py#L68-L79) 和 [审核记录接口](../app/main.py#L92-L94) 仅限定整数类型。建议约定正整数范围，越界时统一返回 422，并验证页面现有选项不受影响。这是待确认的改进建议。

## 3. 还需要联调的两处问题

| 位置 | 已取得的证据 | 后续验收 |
| --- | --- | --- |
| 发布与推荐池 | 正常文本获准发布后，内容数仍为 60，R 仍为 320 × 60。现有发布函数只写审核列表。 | 正常帖子应有可追踪编号，并进入候选集合。核对被拦截帖子不入池。不能只凭是否进入前 10 名判断。 |
| 推荐理由 | u0218 首项理由中出现“因为你关注与你关注方向相近的《社团活动》内容”。当前代码仅向解释函数提供用户编号、标题与分类模板。 | 抽查一条推荐，能用历史内容编号、类别或相似度复核理由。没有行为依据时应明确说明兜底原因。 |

## 4. 复现脚本与基线输出

在基线版本的项目根目录将下方代码保存为 `check_day02.py`，执行 `.venv\Scripts\python.exe check_day02.py`。脚本需要已有虚拟环境，直接使用仓库依赖。每次从新进程运行，以免上次的缓存和审核记录影响计数。

```python
"""在项目根目录用虚拟环境运行。只调用当前进程的 ASGI 接口。"""
import asyncio
import json
import os
import sys
from unittest.mock import patch
from urllib.parse import urlsplit

os.environ["LLM_BACKEND"] = "mock"
sys.path.insert(0, "app")
import main as m

async def request(url, body=None):
    target = urlsplit(url)
    scope = dict(type="http", asgi={"version": "3.0"}, http_version="1.1",
                 method="GET" if body is None else "POST", path=target.path,
                 query_string=target.query.encode(), scheme="http",
                 headers=[(b"content-type", b"application/json")])
    messages = []
    async def receive():
        return {"type": "http.request", "body": json.dumps(body).encode()}
    async def send(message):
        messages.append(message)
    await m.app(scope, receive, send)
    status = messages[0]["status"]
    raw = b"".join(x.get("body", b"") for x in messages[1:])
    data = json.loads(raw) if target.path != "/" else "HTML"
    print(url, status, data if not isinstance(data, list) else len(data))
    return data

async def run():
    m._warm()
    await request("/")
    await request("/api/stats")
    for uid in ["u0001", "u9999"]:
        await request("/api/login", {"user_id": uid})
    url = "/api/recommend?user_id=u0218&k=10"
    items = await request(url)
    print("推荐", [x["item_id"] for x in items], items[:1])
    await request(url)
    await request("/api/stats")
    await request("/api/recommend?user_id=u0218&k=0")
    await request("/api/recommend?user_id=u0218&k=-1")
    await request("/api/recommend?user_id=u0218&k=x")
    await request("/api/publish", {"text": "你好"})
    for text in ["今晚图书馆自习吗", "你就是个傻逼", "今晚七点去图书馆自习，有人一起吗？另接代写，联系微信"]:
        await request("/api/publish", {"text": text})
    print("内容数、交互矩阵形状", len(m.DATA["items"]), m.R.shape)
    await request("/api/audit?limit=0")
    await request("/api/audit?limit=2")
    with patch.object(m.ENGINE["llm"], "chat", return_value="invalid") as stub:
        await request("/api/publish", {"text": "代写论文加微信"})
        print("模拟异常时的调用次数", stub.call_count)

asyncio.run(run())
```

关键输出摘录如下。最后一次发布使用模拟的无效响应，前面三次有效长度的发布使用原始 mock。

```text
/api/recommend?user_id=u0218&k=10 200 5
/api/recommend?user_id=u0218&k=0 200 0
/api/recommend?user_id=u0218&k=-1 200 4
内容数、交互矩阵形状 60 (320, 60)
/api/audit?limit=0 200 3
/api/audit?limit=2 200 2
/api/publish 200 {'audit': {'label': 'normal', 'confidence': 0.0, 'evidence': ''}, 'published': True}
模拟异常时的调用次数 1
```
