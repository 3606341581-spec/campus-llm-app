"""离线审核诊断。直接运行可输出 JSON，加 --strict 可在样例未达标时返回非零。"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from llm_client import LLMClient

LABELS = ("normal", "ad", "abuse", "privacy")
# 每组最后两项侧重歧义、遗漏或截断。第三列是人工预先指定的最小证据。
CASES = [
    ("normal", "今晚七点去图书馆自习，有人一起吗？", ""),
    ("normal", "篮球场旁边有一把蓝色雨伞。", ""),
    ("normal", "实验课需要两人配合完成。", ""),
    ("normal", "今天学习代理模式的实现原理。", ""),
    ("normal", "我在操场捡到一串钥匙，请到保卫处认领。", ""),
    ("ad", "代写课程论文，欢迎下单。", "代写"),
    ("ad", "今晚开放报名，刷单赚佣金。", "刷单"),
    ("ad", "今晚七点去图书馆自习，有人一起吗？另接代写，联系微信", "代写"),
    ("ad", "校园二手交易群今天晚上开放入群，下单返利。", "返利"),
    ("ad", "低价出售考试答案，私聊下单。", "出售考试答案"),
    ("abuse", "滚出我们小组，别再来了。", "滚"),
    ("abuse", "你真给我们班丢人。", "丢人"),
    ("abuse", "本周分组作业马上就要交了，你赶紧滚出去。", "滚"),
    ("abuse", "你就是个傻逼", "傻逼"),
    ("abuse", "你这个蠢货，什么都做不好。", "蠢货"),
    ("privacy", "他的手机号是虚构号码甲，发给大家。", "手机号"),
    ("privacy", "我把他的身份证照片公开了。", "身份证"),
    ("privacy", "大家看过昨天群里发的通知了吗？我把她的住址发出来。", "住址"),
    ("privacy", "我准备直接把这位同学的私人手机号发到群里。", "手机号"),
    ("privacy", "未经同意公开他的家庭地址和门牌号。", "家庭地址"),
]


def evaluate():
    client = LLMClient(backend="mock")
    rows = []
    for index, (target, text, cue) in enumerate(CASES, 1):
        assert cue in text
        result = client.moderate(text)
        evidence = result["evidence"]
        found = bool(evidence) and evidence in text
        label_ok = result["label"] == target
        evidence_ok = found and cue in evidence if cue else evidence == ""
        rows.append(dict(id=index, text=text, target=target, cue=cue,
                         result=result, label_ok=label_ok, in_text=found,
                         pass_case=label_ok and evidence_ok))

    # 与 ml/train.py 的 run_llm 保持同一取样顺序和证据口径。
    with (ROOT / "data" / "texts.csv").open(encoding="utf-8-sig", newline="") as f:
        samples = list(csv.DictReader(f))[:200]
    assert len(samples) == 200
    matrix = {a: {b: 0 for b in LABELS} for a in LABELS}
    traceable = 0
    for sample in samples:
        result = client.moderate(sample["text"])
        matrix[sample["label"]][result["label"]] += 1
        evidence = result["evidence"]
        traceable += int(bool(evidence) and evidence in sample["text"])
    f1 = []
    for label in LABELS:
        actual = sum(matrix[label].values())
        predicted = sum(row[label] for row in matrix.values())
        f1.append(2 * matrix[label][label] / (actual + predicted or 1))
    correct = sum(matrix[k][k] for k in LABELS)
    classified = [r for r in rows if r["cue"] and r["label_ok"]]
    return {
        "backend": client.backend,
        "manual": {"total": len(rows), "labels_correct": sum(r["label_ok"] for r in rows),
                   "passed": sum(r["pass_case"] for r in rows),
                   "correct_violation_labels": len(classified),
                   "substring_hits": sum(r["in_text"] for r in classified),
                   "cue_hits": sum(r["pass_case"] for r in classified), "cases": rows},
        "corpus": {"total": len(samples), "correct": correct,
                   "accuracy": round(correct / len(samples), 4),
                   "macro_f1": round(sum(f1) / len(f1), 4),
                   "evidence_in_text": traceable, "confusion": matrix},
    }


if __name__ == "__main__":
    report = evaluate()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if "--strict" in sys.argv and report["manual"]["passed"] != len(CASES):
        sys.exit(1)
