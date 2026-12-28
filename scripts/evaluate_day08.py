"""固定两个提交，在同一批文本上复现离线审核结果。只需 Python 标准库和 Git。"""
import argparse
import ast
import csv
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REVISIONS = {
    "before": "04a559af0ba8cebccbcde9643208217697e2a9f8",
    "after": "56705301df6818d754a50f675a1e36f347cb12b7",
}
LABELS = ("normal", "ad", "abuse", "privacy")


def read_at(repo, rev, path):
    data = subprocess.check_output(["git", "--git-dir=" + str(repo / ".git"), "show", f"{rev}:{path}"])
    return data.decode("utf-8-sig")


def load_client(repo, rev, folder):
    path = Path(folder) / (rev + ".py")
    path.write_text(read_at(repo, rev, "ml/llm_client.py"), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("audit_" + rev, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LLMClient(backend="mock")


def metrics(rows, key):
    matrix = {y: {p: 0 for p in LABELS} for y in LABELS}
    traceable = 0
    for row in rows:
        pred = row[key]
        matrix[row["label"]][pred["label"]] += 1
        evidence = pred["evidence"]
        traceable += int(bool(evidence) and evidence in row["text"])
    f1 = {}
    for label in LABELS:
        actual = sum(matrix[label].values())
        predicted = sum(row[label] for row in matrix.values())
        f1[label] = 2 * matrix[label][label] / (actual + predicted or 1)
    correct = sum(matrix[k][k] for k in LABELS)
    blocked = len(rows) - sum(row["normal"] for row in matrix.values())
    return dict(correct=correct, accuracy=round(correct / len(rows), 4),
                macro_f1=round(sum(f1.values()) / len(f1), 4),
                class_f1={k: round(v, 4) for k, v in f1.items()},
                normal_blocked=sum(matrix["normal"].values()) - matrix["normal"]["normal"],
                violations_allowed=len(rows) - blocked - matrix["normal"]["normal"],
                blocked=blocked, evidence_in_text=traceable,
                evidence_rate=round(traceable / len(rows), 4), confusion=matrix)


def compare(rows):
    changes = {"fixed": [], "regressed": [], "still_wrong": []}
    for row in rows:
        old = row["before"]["label"] == row["label"]
        new = row["after"]["label"] == row["label"]
        if old and new:
            continue
        changes["regressed" if old else "fixed" if new else "still_wrong"].append(row["text_id"])
    return {"total": len(rows), **{k: metrics(rows, k) for k in REVISIONS}, "errors": changes}


def evaluate(repo):
    csv_text = read_at(repo, REVISIONS["before"], "data/texts.csv")
    if csv_text != read_at(repo, REVISIONS["after"], "data/texts.csv"):
        raise ValueError("两个版本的数据不同")
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == len({r["text_id"] for r in rows}) == 900
    tree = ast.parse(read_at(repo, REVISIONS["after"], "scripts/check_moderation.py"))
    cases = next(ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CASES")
    manual = {}
    with tempfile.TemporaryDirectory() as folder:
        for key, rev in REVISIONS.items():
            client = load_client(repo, rev, folder)
            for row in rows:
                row[key] = client.moderate(row["text"])
            hits, correct, passed = [], 0, 0
            for i, (label, text, cue) in enumerate(cases, 1):
                result = client.moderate(text)
                ev = result["evidence"]
                ok = result["label"] == label
                correct += int(ok)
                if cue and ok and cue in ev and ev in text:
                    hits.append(i)
                passed += int(i in hits or (not cue and ok and not ev))
            manual[key] = dict(total=len(cases), correct=correct, passed=passed,
                               violation_cases=sum(bool(c) for _, _, c in cases), cue_hits=hits)
    first = {r["text"] for r in rows[:200]}
    rest = [r for r in rows[200:] if r["text"] not in first]
    annotations = {}
    for row in rows:
        annotations.setdefault(row["text"], set()).add(row["label"])
    groups = {}
    for group in sorted({row["label_source"] for row in rows}):
        subset = [r for r in rows if r["label_source"] == group]
        groups[group] = dict(total=len(subset), **{k: metrics(subset, k) for k in REVISIONS})
    examples = [{**r, "same_text_labels": sorted(annotations[r["text"]])}
                for r in rows[:200] if r["text_id"] in {"t0471", "t0137", "t0304", "t0612"}]
    return dict(groups=groups, conflicting_texts=sum(len(v) > 1 for v in annotations.values()),
                examples=examples, versions=REVISIONS, backend="mock", manual=manual,
                baseline200=compare(rows[:200]), all900=compare(rows),
                outside_first200=compare(rest) if rest else None,
                unique_texts=len({r["text"] for r in rows}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(evaluate(args.repo), ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result, encoding="utf-8")
    else:
        print(result, end="")
