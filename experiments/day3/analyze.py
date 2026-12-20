"""Day 3: read project data, write statistics and a figure beside this file."""
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] if (OUT.parents[1] / "ml/data.py").exists() else Path.cwd()
sys.path.insert(0, str(ROOT / "ml"))
import data


def audit(rows):
    return dict(rows=len(rows),
                blank_cells=sum(not (v or "").strip() for r in rows for v in r.values()),
                duplicate_rows=len(rows)-len({tuple(r.values()) for r in rows}))


def describe(values):
    return dict(min=min(values), median=median(values), mean=round(mean(values), 4),
                max=max(values), histogram=dict(sorted(Counter(values).items())))


def analyze():
    tables = {}
    for name in ["users", "items", "interactions", "texts", "social", "context"]:
        with (ROOT / "data" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            tables[name] = list(csv.DictReader(f))
    u, it, events, texts, edges, context = tables.values()
    users = {r["user_id"] for r in u}
    items = {r["item_id"] for r in it}
    pairs = {(r["user_id"], r["item_id"]) for r in events}
    counts = Counter(a for a, b in pairs)
    links = {tuple(sorted((r["src"], r["dst"]))) for r in edges}
    degree = Counter(a for pair in links for a in pair)
    labels = defaultdict(set)
    for r in texts:
        labels[r["text"]].add(r["label"])
    # Match ml/train.py, including row order and the exact train/test split.
    train, test = data.train_test_split(texts, 0.25, seed=7)
    known = {r["text"] for r in train}
    keys = ("user_id", "item_id", "hour", "device")
    mismatches = sum(any(r[k] != c[k] for k in keys) for r,c in zip(events, context))
    if mismatches or len(events) != len(context):
        raise ValueError("Context and interaction rows do not match")
    def errors(rule):
        return sum(int(c["is_weekend"]) != rule(r) for r,c in zip(events, context))

    return {
        "quality": {name: audit(rows) for name,rows in tables.items()},
        "duplicate_ids": {name: len(tables[name])-len({r[key] for r in tables[name]})
                          for name,key in [("users","user_id"),("items","item_id"),("texts","text_id")]},
        "interaction": dict(unique_pairs=len(pairs), repeated_pairs=len(events)-len(pairs),
            invalid_rows=sum(r["user_id"] not in users or r["item_id"] not in items for r in events),
            density=round(len(pairs)/(len(users)*len(items)), 6),
            posts_per_user=describe([counts[a] for a in users]),
            action=Counter(r["action"] for r in events), device=Counter(r["device"] for r in events),
            flagged=sum(int(r["is_noise"]) for r in events)),
        "text": dict(labels=Counter(r["label"] for r in texts),
            sources=Counter(r["label_source"] for r in texts), unique=len(labels),
            repeat_rows=len(texts)-len(labels), conflicting_strings=sum(len(v)>1 for v in labels.values()),
            split_seed=7, test_rows=len(test), test_seen_in_train=sum(r["text"] in known for r in test)),
        "social": dict(unique_edges=len(links), repeated_edges=len(edges)-len(links),
            self_loops=sum(a==b for a,b in links), invalid_nodes=len(set(degree)-users),
            isolated=len(users-set(degree)), degree=describe([degree[a] for a in users]),
            mean_weight=round(mean(float(r["weight"]) for r in edges),4)),
        "context": dict(mismatched_rows=mismatches,
            evening_errors=errors(lambda r: int(r["hour"]) >= 18),
            weekend_errors=errors(lambda r: datetime.fromisoformat(r["ts"]).weekday() >= 5))
    }


def figure(stats):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="800" viewBox="0 0 1200 800">',
           '<rect width="1200" height="800" fill="#f1f5f9"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def text(x, y, value, size=18, bold=400, color="#17324b", anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" '
                   f'fill="{color}" text-anchor="{anchor}">{escape(str(value))}</text>')

    def panel(x, y, title, rows, color):
        svg.append(f'<rect x="{x}" y="{y}" width="550" height="294" rx="16" fill="white"/>')
        text(x+26, y+44, title, 23, 700)
        total = sum(rows.values())
        for i, (name, n) in enumerate(rows.items()):
            cy = y+70+(i+0.5)*200/len(rows)
            text(x+26, cy+6, name)
            for width, fill in [(270, "#edf2f7"), (270*n/total, color)]:
                svg.append(f'<rect x="{x+140}" y="{cy-9}" width="{width:.2f}" height="18" rx="4" fill="{fill}"/>')
            text(x+522, cy+6, f"{n}  {n/total:.1%}", 16, 500, anchor="end")

    def group(hist, cuts):
        return {f"{lo}–{hi}": sum(n for k,n in hist.items() if lo <= k <= hi)
                for lo,hi in cuts}

    a, t, s = stats["interaction"], stats["text"]["labels"], stats["social"]
    text(40, 58, "校园社群  /  数据分布", 34, 700)
    text(1158, 55, "DAY 03     •     2026.12.18", 18, 600, "#476681", "end")
    panel(40, 94, "交互行为  ·  记录数", {"点击": a["action"]["click"], "收藏": a["action"]["collect"]}, "#137c80")
    panel(610, 94, "文本标签  ·  消息数", dict(zip(["正常","广告","辱骂","隐私"],
          [t[k] for k in ("normal","ad","abuse","privacy")])), "#4262b6")
    panel(40, 408, "每人交互的帖子数  ·  用户数", group(a["posts_per_user"]["histogram"],
          [(0,4),(5,9),(10,19),(20,39),(40,60)]), "#137c80")
    panel(610, 408, "每人好友数  ·  用户数", group(s["degree"]["histogram"],
          [(0,3),(4,5),(6,7),(8,9),(10,15)]), "#4262b6")
    text(42, 753, "来源  data/*.csv    |    条长表示组内占比，灰色全长为 100%。下排按全部用户统计，包含零交互用户。", 17, 400, "#49647d")
    svg.append("</g></svg>")
    (OUT / "distribution.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    result = analyze()
    output = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    (OUT / "stats.json").write_text(output + "\n", encoding="utf-8")
    figure(result)
    print("Done: stats.json, distribution.svg")
    print("Text labels:", result["text"]["labels"])
    print("Test rows seen in train:", result["text"]["test_seen_in_train"])

