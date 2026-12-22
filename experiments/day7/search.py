"""Reproduce the grouped K-Means search with the project implementation."""
import csv
import json
import sys
from itertools import product
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] if (OUT.parents[1]/"ml/cluster.py").exists() else Path.cwd()
sys.path.insert(0, str(ROOT / "ml"))
import cluster
import data

KS = range(2, 9)
SEEDS = (7, 17, 27, 42, 52)
LIMITS = (5, 15, 100)


def save(name, rows):
    with (OUT/name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def trace(X, k, seed):
    # Identical initialization makes each run of length i a prefix of the next.
    previous = None
    values = []
    for i in range(1, max(LIMITS)+1):
        labels, centers, loss = cluster.kmeans(X,k,seed=seed,iters=i)
        if previous is not None and np.array_equal(previous,labels):
            break
        if values:
            assert loss <= values[-1]["inertia"] + 1e-8
        values.append(dict(k=k, seed=seed, update=i, inertia=float(loss)))
        previous = labels
    return values


def stable(X, labels, centers):
    d = ((X.astype(float)[:,None,:]-centers[None,:,:])**2).sum(axis=2)
    return bool(np.array_equal(labels,d.argmin(axis=1)))


def main():
    d = data.load_all(str(ROOT/"data"))
    R = data.build_matrix(d["inter"],len(d["users"]),len(d["items"]))
    X = R/(np.linalg.norm(R,axis=1,keepdims=True)+1e-9)
    runs, history, grid = [], [], []
    for k,seed in product(KS,SEEDS):
        path = trace(X,k,seed)
        history.extend(path)
        for cap in LIMITS:
            y,C,loss = cluster.kmeans(X,k,seed=seed,iters=cap)
            steps = min(len(path),cap)
            assert np.isclose(path[steps-1]["inertia"],loss)
            sizes = np.bincount(y,minlength=k)
            runs.append(dict(k=k,seed=seed,limit=cap,updates=steps,stable=stable(X,y,C),
                silhouette=cluster.silhouette(X,y), inertia=float(loss),
                min_size=int(sizes.min()),max_size=int(sizes.max())))
    for k,cap in product(KS,LIMITS):
        group = [r for r in runs if r["k"]==k and r["limit"]==cap]
        vals = [r["silhouette"] for r in group]
        grid.append(dict(k=k,limit=cap,mean_sil=float(np.mean(vals)),sd_sil=float(np.std(vals)),
            mean_inertia=float(np.mean([r["inertia"] for r in group])),
            stable_count=sum(r["stable"] for r in group),min_size=min(r["min_size"] for r in group)))
    # Require all starts to stabilize with no empty cluster, then prefer high mean.
    valid = [g for g in grid if g["stable_count"]==len(SEEDS) and g["min_size"]>0]
    best = min(valid,key=lambda g:(-g["mean_sil"],g["sd_sil"],g["limit"],g["k"]))
    candidates = [r for r in runs if r["k"]==best["k"] and r["limit"]==best["limit"]]
    chosen = min(candidates,key=lambda r:(r["inertia"],r["seed"]))
    labels,_,_ = cluster.kmeans(X,chosen["k"],chosen["seed"],chosen["limit"])
    profiles = []
    for j in range(best["k"]):
        sub = R[labels==j]
        profiles.append(dict(cluster=j,users=len(sub),mean_posts=float(sub.sum(1).mean())))
    result = dict(seeds=SEEDS,limits=LIMITS,total=len(runs),selected=best,
        representative=chosen,profiles=profiles,highest_single=max(runs,key=lambda r:r["silhouette"]))
    save("search.csv",runs)
    save("grid.csv",grid)
    save("history.csv",history)
    output = json.dumps(result,indent=2,allow_nan=False)
    (OUT/"summary.json").write_text(output+"\n",encoding="utf-8")
    print(output)


if __name__=="__main__":
    main()
