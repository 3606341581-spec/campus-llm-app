"""离线单进程基准。--root 可指向另一份项目，便于用同一脚本复测旧版。"""
import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter_ns as clock
from unittest.mock import patch


def p95(values):
    return round(sorted(values)[math.ceil(len(values) * .95) - 1] / 1e6, 6)


async def request(main, uid, k):
    scope = dict(type="http", http_version="1.1", method="GET", scheme="http",
                 path="/api/recommend", headers=[],
                 query_string=f"user_id={uid}&k={k}".encode())
    messages = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(msg):
        messages.append(msg)

    await main.app(scope, receive, send)
    if messages[0]["status"] != 200:
        raise RuntimeError(messages)
    return b"".join(m.get("body", b"") for m in messages)


async def run(main, rounds, k):
    users = sorted(main.USER_IDS)
    start = clock()
    main._warm()
    warm_ms = (clock() - start) / 1e6
    await request(main, users[0], k)
    results = {"users": len(users), "rounds": rounds, "k": k,
               "warm_ms": round(warm_ms, 4), "p95_ms": {}}
    expected = {}
    for transport in ("handler", "asgi"):
        for phase in ("miss", "hit"):
            samples = []
            for _ in range(rounds):
                main.ENGINE["cache"].clear()
                if phase == "hit":
                    for uid in users:
                        main.recommend(uid, k)
                    if len(main.ENGINE["cache"]) != len(users):
                        raise AssertionError("缓存预填失败")
                for uid in users:
                    start = clock()
                    if transport == "handler":
                        body = main.recommend(uid, k).body
                    else:
                        body = await request(main, uid, k)
                    samples.append(clock() - start)
                    if expected.setdefault(uid, body) != body:
                        raise AssertionError(uid)
            results["p95_ms"][transport + "_" + phase] = p95(samples)

    # 单独采集未命中阶段耗时，不在主计时循环内插桩。
    stages = {"explain": [], "json": [], "other": []}
    elapsed = {}

    def timed(key, fn):
        def wrapped(*a, **kw):
            start = clock()
            result = fn(*a, **kw)
            elapsed[key] += clock() - start
            return result
        return wrapped

    with patch.object(main, "explain_item", timed("explain", main.explain_item)), \
         patch.object(main.JSONResponse, "render", timed("json", main.JSONResponse.render)):
        for _ in range(rounds):
            main.ENGINE["cache"].clear()
            for uid in users:
                elapsed.update(explain=0, json=0)
                start = clock()
                main.recommend(uid, k)
                total = clock() - start
                for key in elapsed:
                    stages[key].append(elapsed[key])
                stages["other"].append(total - sum(elapsed.values()))
    results["miss_stage_p95_ms"] = {key: p95(v) for key, v in stages.items()}
    results["body_sha256"] = hashlib.sha256(b"\n".join(expected.values())).hexdigest()
    results["returned"] = sum(len(json.loads(b)) for b in expected.values())
    return results


def verify_feeds(main):
    """在两个版本分别执行 --verify，按相同顺序比较完整响应摘要。"""
    main._warm()
    digest = hashlib.sha256()
    count = 0
    for post in (None, "代写论文加微信", "今晚一起去图书馆自习", "明天操场一起锻炼"):
        if post:
            uid = "u0001" if "图书馆" in post else "u0218"
            main.publish(main.PublishRequest(user_id=uid, text=post))
        for uid in sorted(main.USER_IDS):
            for k in (1, 5, 10, 20, 60):
                digest.update(main.recommend(uid, k).body + b"\n")
                count += 1
    return {"requests": count, "body_sha256": digest.hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.environ.update(LLM_BACKEND="mock", OPENBLAS_NUM_THREADS="1")
    sys.path.insert(0, str(args.root.resolve()))
    from app import main
    if args.rounds < 1 or not 1 <= args.k <= main.N_I:
        parser.error("检查 rounds 与 k 的范围")
    result = verify_feeds(main) if args.verify else asyncio.run(run(main, args.rounds, args.k))
    print(json.dumps(result, indent=2))
