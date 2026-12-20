# 校园社群平台的系统架构与接口约定

2026 年 12 月 17 日 · 后端组 · 基线 `backend@d5a445e`

浏览器打开一个页面，登录、发布、推荐和审核记录各占一个区域。页面通过 5 个 JSON 接口访问 FastAPI。启动服务后，推荐使用 ItemKNN，审核与推荐解释共用一个模型客户端。本次复测显式使用离线规则 `mock`。

## 1. 从页面到数据

```mermaid
flowchart TD
    UI["浏览器 · index.html"] -->|"fetch"| API["FastAPI · app/main.py"]
    API -->|"登录、统计"| DATA["用户与内容数据"]
    API -->|"发布"| MOD["moderate 审核文本"]
    API -->|"查询记录"| LOG["内存审核记录"]
    MOD -->|"追加结果"| LOG
    API -->|"请求推荐"| CACHE{"命中推荐缓存？"}
    CACHE -->|"是"| OUT["返回推荐列表"]
    CACHE -->|"否"| KNN["ItemKNN 评分与候选筛选"]
    KNN --> WHY["explain 生成推荐理由"]
    WHY -->|"写入缓存"| OUT
    MOD --> MODEL["LLMClient · 离线规则或模型接口"]
    WHY --> MODEL
    CSV["data 目录中的 CSV"] -->|"启动时读取"| DATA
    DATA -->|"构建交互矩阵 R"| KNN
```

图中没有从审核通过到推荐池的连线。当前发布接口只追加审核记录并返回发布标记，推荐候选仍来自服务启动时读取的内容表。

| 代码位置 | 职责与边界 |
| --- | --- |
| [app/static/index.html](../app/static/index.html) | 页面加载时查询统计和审核记录，每 15 秒更新统计。登录成功后请求推荐，发布后刷新审核记录。 |
| [app/main.py](../app/main.py) | 组织路由、校验用户、组装响应，维护推荐缓存和审核记录。进程重启后这两项清空。 |
| [ml/data.py](../ml/data.py) | 读取用户、内容、交互、社交、文本和情境 6 张 CSV 表。交互矩阵中 1 表示有交互，0 表示无交互。 |
| [ml/recommend.py](../ml/recommend.py) | 启动时拟合 ItemKNN。缓存未命中时计算评分矩阵，后端再取目标用户对应的行。 |
| [ml/llm_client.py](../ml/llm_client.py) | 审核文本并生成推荐理由。默认走 mock，部分外部请求异常会退回离线规则。 |

## 2. 前后端接口表

本地入口为 `http://127.0.0.1:8000/`。首页 `GET /` 返回 HTML。以下 POST 请求发送 JSON 对象，GET 参数放在 URL 查询串中。表中记录基线行为，供两人联调时对照。

| 方法与路径 | 输入示例与默认值 | 成功响应 | 异常与边界 |
| --- | --- | --- | --- |
| `POST /api/login` | `{"user_id":"u0001"}` | `{"user_id":"u0001","name":"用户0001"}` | 未知用户返回 404。登录只校验编号，不创建会话。 |
| `POST /api/publish` | `{"text":"今晚图书馆自习吗"}` | `audit` 为审核结果，`published` 为布尔值 | 去除首尾空白后不足 4 个字符返回 400。被拦截的有效请求仍返回 200。 |
| `GET /api/recommend` | 必填 `user_id`，整数 `k` 默认 10，页面可选 5、10、20 | 数组，每项含 `item_id, title, category, score, reason` | 未知用户返回 404，非整数 k 返回 422。当前无正数限制。 |
| `GET /api/audit` | 整数 `limit` 默认 20，页面请求 15 | 数组，每项含 `text, label, confidence, evidence` | 接口按写入顺序截取最近记录，前端反转为最新在前。当前 limit=0 会返回全部。 |
| `GET /api/stats` | 无 | `users, items, interactions, llm_backend, llm_model, warm_sec, cache_size` | `warm_sec` 为预热秒数，`cache_size` 为缓存条目数。判断审核后端要看 `llm_backend`。 |

### 发布和审核

用“今晚图书馆自习吗”复测，实际响应如下。

```json
{
  "audit": {"label": "normal", "confidence": 0.62, "evidence": ""},
  "published": true
}
```

四种预期标签为 `normal`（正常）、`ad`（广告）、`abuse`（辱骂）和 `privacy`（隐私）。置信度约定为 0 到 1。非正常文本应提供覆盖触发词的原文片段。当前离线规则固定返回 0.62，且未完整校验模型字段。

### 推荐与缓存

请求 `GET /api/recommend?user_id=u0218&k=10` 实际返回 5 项。以下为第一项，保留原始措辞。

```json
{
  "item_id": "i0027",
  "title": "内容27",
  "category": "社团活动",
  "score": 2.5262,
  "reason": "因为你关注与你关注方向相近的《社团活动》内容，所以为你推荐。"
}
```

## 3. 与算法组的联调约定

- **编号与矩阵。** 当前 R 的形状为 320 × 60。用户 `u0218` 对应下标 217，内容 `i0027` 对应下标 26。评分矩阵应与 R 同形，行列顺序保持一致。
- **两个数量参数。** `ItemKNN(topk=30)` 控制每项保留的相似邻居数，接口的 `k=10` 控制最多展示几项。切换推荐算法时保留现有响应字段。
- **在线与离线。** Web 端虽然构建了社交矩阵 W，当前推荐只调用 ItemKNN。MF、SocialMF 的离线对比结果应单独记录。
- **缓存。** 缓存键由用户编号和 k 组成，例如 `u0218:10`。从空缓存连续发送两次相同请求后，缓存条数为 1。更换模型或数据后，基线复测前应重启服务，避免复用旧结果。

本次未改动接口。后续如需增加推荐依据字段、批量入口或发布内容编号，两人先确认字段含义、异常响应和兼容方式，再更新此表。
