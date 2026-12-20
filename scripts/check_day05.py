"""离线复测。--strict 用于修复后检查，默认只记录结果。"""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["LLM_BACKEND"] = "mock"
from app import main
from check_moderation import evaluate


def check_recommendations(k=10):
    main._warm()
    main.ENGINE["cache"].clear()
    seen = {u["user_id"]: set() for u in main.DATA["users"]}
    for r in main.DATA["inter"]:
        seen[r["user_id"]].add(r["item_id"])
    catalog = {r["item_id"] for r in main.DATA["items"]}
    summary = dict(users=len(seen), returned=0, seen_again=0, bad_count=0,
                   duplicates=0, unknown=0, cache_mismatch=0, examples={})
    # 同一进程内评分矩阵与用户无关，此处仍逐个调用原接口以覆盖实际筛选逻辑。
    for uid, history in seen.items():
        result = json.loads(main.recommend(uid, k).body)
        ids = [r["item_id"] for r in result]
        expected = min(k, len(catalog - history))
        summary["returned"] += len(ids)
        summary["seen_again"] += sum(i in history for i in ids)
        summary["bad_count"] += int(len(ids) != expected)
        summary["duplicates"] += len(ids) - len(set(ids))
        summary["unknown"] += len(set(ids) - catalog)
        summary["cache_mismatch"] += int(json.loads(main.recommend(uid, k).body) != result)
        if uid in ("u0001", "u0218"):
            summary["examples"][uid] = dict(history=len(history), expected=expected, ids=ids)
    return summary


def check_model_evidence():
    client = main.llm_client.LLMClient(backend="mock")
    text = "下课以后一起去操场打篮球，另接代写论文"
    checks = {}
    for name, proposal in (("valid", "代写论文"), ("invented", "虚构证据"),
                           ("irrelevant", "下课以后"), ("empty", "")):
        raw = json.dumps(dict(label="ad", confidence=0.8, evidence=proposal))
        with patch.object(client, "chat", return_value=raw):
            evidence = client.moderate(text)["evidence"]
        checks[name] = bool(evidence and evidence in text and "代写" in evidence
                            and (name != "valid" or evidence == proposal))
    return checks


if __name__ == "__main__":
    rec = check_recommendations()
    checks = check_model_evidence()
    moderation = evaluate()
    report = dict(recommend=rec, model_evidence=checks, moderation=moderation)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if "--strict" in sys.argv:
        errors = ("seen_again", "bad_count", "duplicates", "unknown", "cache_mismatch")
        manual = moderation["manual"]
        if (any(rec[key] for key in errors) or not all(checks.values())
                or manual["passed"] != manual["total"]):
            sys.exit(1)
