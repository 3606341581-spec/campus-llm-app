"""Paired recommendation benchmark. No network, no changes to data or reports."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean, pstdev
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] if (OUT.parents[1]/"ml").exists() else Path.cwd()
sys.path.insert(0, str(ROOT/"ml"))
import data
import recommend as rec
from train import _leave_out

SEEDS = (42, 7, 17, 27, 52)
PARAMS = dict(k=16, epochs=40, lr=0.01, lam=0.05, seed=42)


def save(file, rows):
    with (OUT/file).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def models(train, W, shuffled):
    yield "ItemKNN", rec.ItemKNN(topk=30).fit(train)
    yield "MF", rec.MF(**PARAMS).fit(train)
    # Commit 5801006 used += with +0.6. With -=, -0.6 reproduces it.
    for name, alpha, graph in [("Original", -0.6, W), ("Fixed", 0.6, W),
                               ("Shuffled", 0.6, shuffled)]:
        yield name, rec.SocialMF(alpha=alpha, **PARAMS).fit(train,graph)


def measure(train, test, model, seed, name, details):
    scores = model.score(train)
    assert np.isfinite(scores).all()
    cold = np.flatnonzero(train.sum(axis=1)<3)
    hits = np.zeros(len(train),dtype=int)
    for i, order in enumerate(np.argsort(scores,axis=1)[:,::-1]):
        top = order[train[i,order]==0][:10]
        assert len(top)==10
        hits[i] = int(test[i,top].sum())
        if i in cold:
            fmt = lambda indices: " ".join(f"i{j+1:04d}" for j in indices)
            details.append(dict(split=seed,model=name,user=f"u{i+1:04d}",
                train_n=int(train[i].sum()),held_out=fmt(np.flatnonzero(test[i])),
                top10=fmt(top),hits=int(hits[i])))
    count = len(cold)
    cold_hits = int(hits[cold].sum())
    positive = int(test[cold].sum())
    eligible = int((test[cold].sum(axis=1)>0).sum())
    p = int(hits.sum())/(len(train)*10)
    r = int(hits.sum())/int(test.sum())
    cp = cold_hits/(count*10)
    np.testing.assert_allclose([p,r,cp],[rec.precision_at_k(train,test,scores),
        rec.recall_at_k(train,test,scores),rec.cold_start_users(train,test,scores)[0]],rtol=1e-6)
    return dict(split=seed,model=name,p10=p,r10=r,cold_p10=cp,cold_r10=cold_hits/positive,
        cold_hits=cold_hits,cold_users=count,evaluable=eligible,cold_positives=positive,
        all_hits=int(hits.sum()),all_positives=int(test.sum()))


def main():
    d = data.load_all(str(ROOT/"data"))
    n = len(d["users"])
    R = data.build_matrix(d["inter"],n,len(d["items"]))
    W = np.zeros((n,n),dtype=np.float32)
    for a,b,w in data.social_edges(d["social"],n):
        W[a,b]=W[b,a]=w
    order = np.random.default_rng(2026).permutation(n)
    shuffled = W[np.ix_(order,order)]
    rows, details = [], []
    baseline = json.loads((ROOT/"experiments/day1/recommend.json").read_text(encoding="utf-8-sig"))
    for seed in SEEDS:
        train,test = _leave_out(R,seed=seed)
        assert np.array_equal(train+test,R) and not np.any(train*test)
        for name,model in models(train,W,shuffled):
            row = measure(train,test,model,seed,name,details)
            if seed==42 and name in ("ItemKNN","MF","Original"):
                ref = baseline[{"ItemKNN":"itemknn","MF":"mf","Original":"socialmf"}[name]]
                for key in ("p10","r10","cold_p10"):
                    assert abs(row[key]-ref[key.replace("10","@10")])<=0.00005001
            rows.append(row)
        print("Split",seed,"cold hits:",[r["cold_hits"] for r in rows if r["split"]==seed],flush=True)
    summary = []
    for name in dict.fromkeys(r["model"] for r in rows):
        group = [r for r in rows if r["model"]==name]
        stats = dict(model=name)
        for key in ("p10","r10","cold_p10","cold_r10","cold_hits"):
            values = [r[key] for r in group]
            stats[key] = round(mean(values),6)
            stats[key+"_sd"] = round(pstdev(values),6)
        summary.append(stats)
        print(name, "P@10",stats["p10"],"cold P@10",stats["cold_p10"])
    save("runs.csv",rows)
    save("cold_users.csv",details)
    save("summary.csv",summary)


if __name__=="__main__":
    main()
