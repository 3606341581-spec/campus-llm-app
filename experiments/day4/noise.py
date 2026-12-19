"""Compare training filters using identical test data within each split."""
import ast
import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] if (OUT.parents[1]/"ml/data.py").exists() else Path.cwd()
sys.path.insert(0, str(ROOT / "ml"))
import data
import recommend
import supervised
from train import _leave_out, metrics


def template_map():
    # Read only the literal template and topic lists in the generator.
    tree = ast.parse((ROOT/"scripts/gen_data.py").read_text(encoding="utf-8-sig"))
    const = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.walk(tree)
             if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
             and n.targets[0].id in ("tpl", "TOPICS")}
    mapping = {}
    for category, patterns in const["tpl"].items():
        for pattern in patterns:
            for topic in const["TOPICS"]:
                text = pattern.format(t=topic)
                assert mapping.setdefault(text, category) == category
    return mapping


def agreement(rows, ref):
    pairs = Counter((r["label"], ref[r["text"]]) for r in rows)
    classes = sorted(set(ref.values()))
    matrix = np.array([[pairs[a,b] for b in classes] for a in classes])
    n = len(rows)
    po = matrix.trace()/n
    pe = matrix.sum(0) @ matrix.sum(1) / n**2
    assert all((r["label_source"] == "groupB") ==
               (r["label"] != ref[r["text"]]) for r in rows)
    return dict(classes=classes, saved_by_template=matrix.tolist(), n=n,
                disagreements=int(n-matrix.trace()), observed=round(float(po),6),
                chance=round(float(pe),6), kappa=round(float((po-pe)/(1-pe)),6))


def classification(rows, ref, seed):
    # Hold out whole strings. A repeated message cannot appear on both sides.
    groups = sorted({r["text"] for r in rows})
    train, test = map(set, data.train_test_split(groups, 0.25, seed))
    assert not train & test
    fit = [r for r in rows if r["text"] in train]
    evaluate = [r for r in rows if r["text"] in test]
    labels = sorted(set(ref.values()))
    truth = np.array([labels.index(ref[r["text"]]) for r in evaluate])
    assert len(set(truth)) == 4
    result = dict(seed=seed, test_strings=len(test), test_rows=len(evaluate))
    for mode in ("keep", "filter"):
        subset = [r for r in fit if mode == "keep" or r["label_source"] == "groupA"]
        X, y, vocab, names = data.build_text_matrix(subset)
        assert names == labels
        Z = np.zeros((len(evaluate),len(vocab)), dtype=X.dtype)
        for i, row in enumerate(evaluate):
            for ch in row["text"]:
                if ch in vocab:
                    Z[i, vocab[ch]] += 1
        pred = supervised.KNN(k=3).fit(X,y).predict(Z)
        result[mode] = dict(train_rows=len(subset), **metrics(truth,pred))
    return result


def ranking(d, seed):
    shape = len(d["users"]), len(d["items"])
    full = data.build_matrix(d["inter"], *shape)
    clean = data.build_matrix([r for r in d["inter"] if r["is_noise"]=="0"], *shape)
    # Both arms hide the same clean test positives and exclude all prior events.
    train, test = _leave_out(clean, seed=seed)
    keep = train + (full-clean)
    assert not np.any(keep*test) and np.array_equal(keep+test, full)
    result = dict(seed=seed, test_positives=int(test.sum()))
    for mode, R in [("keep",keep), ("filter",train)]:
        scores = recommend.ItemKNN(topk=30).fit(R).score(R)
        result[mode] = dict(train_rows=int(R.sum()),
            p10=round(recommend.precision_at_k(keep,test,scores),6),
            r10=round(recommend.recall_at_k(keep,test,scores),6))
    return result


if __name__ == "__main__":
    d = data.load_all(str(ROOT/"data"))
    ref = template_map()
    seeds = [7, 17, 27, 42, 52]
    flagged = [r for r in d["inter"] if r["is_noise"]=="1"]
    result = dict(events=len(d["inter"]), flagged=len(flagged),
                  affected_users=len({r["user_id"] for r in flagged}),
                  flagged_actions=Counter(r["action"] for r in flagged),
                  agreement=agreement(d["texts"],ref))
    print(result)
    for key, runs, fields in [
        ("ItemKNN", [ranking(d,s) for s in seeds], ["p10","r10"]),
        ("KNN", [classification(d["texts"],ref,s) for s in seeds], ["accuracy","macro_f1"])]:
        averages = {mode:{field:round(sum(r[mode][field] for r in runs)/len(runs),6)
                          for field in fields} for mode in ("keep","filter")}
        result[key] = dict(runs=runs, means=averages)
        print(key, averages)
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n", encoding="utf-8")
