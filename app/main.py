"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import os
import sys
import time
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, StrictStr
from fastapi.responses import HTMLResponse, JSONResponse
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


@app.on_event("startup")
def _warm():
    t0 = time.time()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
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
    text = body.text.strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    try:
        res, source = ENGINE["llm"].moderate_with_source(text)
    except llm_client.ModerationUnavailable as exc:
        raise HTTPException(503, "审核暂不可用，请稍后重试") from exc
    ENGINE["audit"].append({"text": text, "source": source, **res})
    return {"audit": res, "source": source, "published": res["label"] == "normal"}


@app.get("/api/recommend")
def recommend(user_id: str, k: Annotated[int, Query(ge=1, le=N_I)] = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    user_id = require_user(user_id)
    ck = f"{user_id}:{k}"
    if ck in ENGINE["cache"]:
        return JSONResponse(ENGINE["cache"][ck])
    i = int(user_id[1:]) - 1
    S = ENGINE["rec"].score(R)
    # 过滤掉该用户已经交互过的内容, 只保留未读候选
    cand = [j for j in np.argsort(S[i])[::-1] if R[i, j] == 0][:k]
    items = {it["item_id"]: it for it in DATA["items"]}
    out = []
    for j in cand:
        it = items[f"i{j + 1:04d}"]
        reason = f"与你关注方向相近的《{it['category']}》内容"
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(S[i, j]), 4),
                    "reason": ENGINE["llm"].explain(user_id, it["title"], reason)})
    # 网络故障时的临时理由不写入长期缓存，恢复后可重新生成。
    if not ENGINE["llm"].cooling_down:
        ENGINE["cache"][ck] = out
    return JSONResponse(out)


@app.get("/api/audit")
def audit(limit: Annotated[int, Query(ge=1, le=MAX_AUDIT_LIMIT)] = 20):
    return ENGINE["audit"][-limit:]


@app.get("/api/stats")
def stats():
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "llm_cooldown": ENGINE["llm"].cooling_down,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": len(ENGINE["cache"])}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
