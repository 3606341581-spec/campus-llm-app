"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import os
import sys
import time
from threading import Lock
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, StrictStr
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"rec": None, "llm": llm_client.LLMClient(), "cache": {}, "audit": []}


POOL_LOCK = Lock()
CACHE_LIMIT = 512
MAX_CACHE_BYTES = 64 * 1024
ITEMS = {it["item_id"]: it for it in DATA["items"]}
ACTIONS = {"click": "点击", "collect": "收藏"}
HISTORY = {}
for row in DATA["inter"]:
    if str(row["is_noise"]) == "0" and row["action"] in ACTIONS:
        HISTORY.setdefault(row["user_id"], {})[row["item_id"]] = row["action"]


@app.on_event("startup")
def _warm():
    t0 = time.time()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    # 单位矩阵逐行取出模型实际保留的邻居权重，避免重复实现 topk 筛选。
    ENGINE["weights"] = ENGINE["rec"].score(np.eye(N_I, dtype=R.dtype))
    # 原始交互矩阵在进程内固定。新帖单独合入，不改变协同过滤分值。
    scores = ENGINE["rec"].score(R)
    ENGINE["scores"] = scores
    ENGINE["ranked"] = [
        [int(j) for j in np.argsort(row)[::-1] if R[i, j] == 0]
        for i, row in enumerate(scores)
    ]
    ENGINE["neighbors"] = [np.argsort(col)[::-1] for col in ENGINE["weights"].T]
    with POOL_LOCK:
        ENGINE["cache"].clear()
        ENGINE.update(hits=0, misses=0, evictions=0)
    ENGINE["warm_sec"] = round(time.time() - t0, 2)


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


USER_IDS = frozenset(u["user_id"] for u in DATA["users"])
MAX_AUDIT_LIMIT = 100


class LoginRequest(BaseModel):
    user_id: StrictStr


class PublishRequest(BaseModel):
    text: StrictStr
    user_id: StrictStr | None = None


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    # 页面直接显示 detail，只回传字段提示，避免回显用户提交的原文。
    errors = exc.errors()
    location = errors[0].get("loc", ()) if errors else ()
    field = location[-1] if location else None
    hints = {
        "user_id": "user_id 必须是字符串",
        "text": "text 必须是字符串",
        "k": f"k 必须是 1 到 {N_I} 之间的整数",
        "limit": f"limit 必须是 1 到 {MAX_AUDIT_LIMIT} 之间的整数",
    }
    return JSONResponse(status_code=422, content={"detail": hints.get(field, "请求格式错误，请检查 JSON")})


def require_user(value: str) -> str:
    uid = value.strip()
    if not uid:
        raise HTTPException(422, "user_id 不能为空")
    if uid not in USER_IDS:
        raise HTTPException(404, "user not found")
    return uid


@app.post("/api/login")
def login(body: LoginRequest):
    uid = require_user(body.user_id)
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: PublishRequest):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    author = require_user(body.user_id) if body.user_id is not None else None
    text = body.text.strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    try:
        res, source = ENGINE["llm"].moderate_with_source(text)
    except llm_client.ModerationUnavailable as exc:
        raise HTTPException(503, "审核暂不可用，请稍后重试") from exc
    post_id = None
    with POOL_LOCK:
        if res["label"] == "normal":
            posts = ENGINE.get("posts", ())
            post_id = f"p{len(posts) + 1:04d}"
            ENGINE["posts"] = posts + ((post_id, author, text),)
            ENGINE["cache"].clear()
        ENGINE["audit"].append({"text": text, "source": source, "post_id": post_id, **res})
    return {"audit": res, "source": source, "published": post_id is not None,
            "post_id": post_id}


def explain_item(uid, item, j):
    history = HISTORY.get(uid, {})
    weights = ENGINE["weights"][:, j]
    for h in ENGINE["neighbors"][j]:
        if weights[h] <= 0:
            break
        ref = f"i{h + 1:04d}"
        if ref not in history:
            continue
        action = history[ref]
        verb = ACTIONS[action]
        fact = f"你曾{verb}《{ITEMS[ref]['title']}》"
        choices = (f"{fact}，这两条内容的互动用户有重合。",
                   f"这条内容和你{verb}过的《{ITEMS[ref]['title']}》有共同的互动用户。")
        client = ENGINE["llm"]
        reason = choices[0]
        origin = "history" if client.backend == "mock" else "fallback"
        if client.backend != "mock" and not client.cooling_down:
            prompt = "只选以下一句原样输出，不能添加事实。" + " 或 ".join(choices)
            reply = client.explain(uid, item["title"], prompt)
            if reply in choices and not client.cooling_down:
                reason = reply
                origin = "model"
        return reason, {"type": "item_knn", "history_id": ref, "action": action,
                        "source": origin, "similarity": round(float(weights[h]), 6)}
    return "你的互动记录中还没有这条内容。", {"type": "unseen"}


@app.get("/api/recommend")
def recommend(user_id: str, k: Annotated[int, Query(ge=1, le=N_I)] = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    user_id = require_user(user_id)
    ck = f"{user_id}:{k}"
    with POOL_LOCK:
        cache = ENGINE["cache"]
        cached = cache.pop(ck, None)
        if cached is not None:
            cache[ck] = cached  # 更新最近访问顺序
            ENGINE["hits"] += 1
        else:
            ENGINE["misses"] += 1
        posts = ENGINE.get("posts", ())
    if cached is not None:
        return Response(cached, media_type="application/json")
    latest = next((p for p in reversed(posts) if p[1] != user_id), None)
    limit = k - int(latest is not None)
    i = int(user_id[1:]) - 1
    scores = ENGINE["scores"][i]
    cand = ENGINE["ranked"][i][:limit]
    out = []
    for j in cand:
        it = ITEMS[f"i{j + 1:04d}"]
        reason, basis = explain_item(user_id, it, j)
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(scores[j]), 4),
                    "reason": reason, "basis": basis})
    if latest:
        post_id, _, title = latest
        out.append({"item_id": post_id, "title": title, "category": "社群新帖",
                    "score": None, "reason": "这条新帖已通过审核，按发布时间展示。",
                    "basis": {"type": "recent"}})
    response = JSONResponse(out)
    # 锁外编码。旧快照、临时降级解释和过大的响应均不进入缓存。
    if (len(response.body) <= MAX_CACHE_BYTES and not ENGINE["llm"].cooling_down
            and not any(x["basis"].get("source") == "fallback" for x in out)):
        with POOL_LOCK:
            if ENGINE.get("posts", ()) is posts:
                cache.pop(ck, None)
                cache[ck] = response.body
                if len(cache) > CACHE_LIMIT:
                    del cache[next(iter(cache))]
                    ENGINE["evictions"] += 1
    return response


@app.get("/api/audit")
def audit(limit: Annotated[int, Query(ge=1, le=MAX_AUDIT_LIMIT)] = 20):
    return ENGINE["audit"][-limit:]


@app.get("/api/stats")
def stats():
    with POOL_LOCK:
        metrics = {key: ENGINE.get(key, 0) for key in ("hits", "misses", "evictions")}
        metrics.update(cache_limit=CACHE_LIMIT, cache_size=len(ENGINE["cache"]),
                       posts=len(ENGINE.get("posts", ())))
    return {**metrics, "users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "llm_cooldown": ENGINE["llm"].cooling_down,
            "warm_sec": ENGINE.get("warm_sec")}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
