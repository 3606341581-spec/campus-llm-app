"""Rebuild the parameter comparison, check the saved logs and compare memberships."""
import csv
import json
import sys
from itertools import combinations, product
from pathlib import Path
from statistics import mean, pstdev
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] if (OUT.parents[1]/"ml").exists() else Path.cwd()
sys.path.insert(0, str(ROOT/"ml"))
import data
import cluster


def read(day, name):
    file = ROOT / "experiments" / day / name
    with file.open(encoding="utf-8-sig", newline="") as f:
        return json.load(f) if name.endswith(".json") else list(csv.DictReader(f))


def write(name, rows):
    with (OUT/name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def group_stats(rows, keys, replicate, metric, expected):
    groups = {}
    for row in rows:
        key = tuple(float(row[k]) for k in keys)
        group = groups.setdefault(key, {})
        rep = int(row[replicate])
        assert rep not in group, (key, rep)
        group[rep] = row
    result = {}
    for key, group in groups.items():
        assert set(group) == set(expected)
        vals = [float(r[metric]) for r in group.values()]
        result[key] = dict(avg=mean(vals), sd=pstdev(vals), low=min(vals), high=max(vals))
    return groups, result


def ari(a, b):
    # Count pairs that share a group under both partitions, correcting for chance.
    table = np.zeros((max(a)+1, max(b)+1), dtype=np.int64)
    np.add.at(table, (a,b), 1)
    def pairs(counts):
        return int(np.sum(counts*(counts-1)//2))
    left, right = pairs(table.sum(0)), pairs(table.sum(1))
    expected = left*right/pairs(len(a))
    denom = (left+right)/2-expected
    return (pairs(table)-expected)/denom if denom else 1.0


def main():
    d6, d7 = read("day6","summary.json"), read("day7","summary.json")
    seeds = d7["seeds"]
    groups, lr = group_stats(read("day6","search.csv"), ("lr","l2","epochs"),
                              "fold","macro_f1",range(1,6))
    runs, km = group_stats(read("day7","search.csv"), ("k","limit"),
                            "seed","silhouette",seeds)
    assert set(lr)==set(product((.05,.2,.5),(.001,.01,.1),(50,150,400)))
    assert set(km)==set(product(range(2,9),(5,15,100)))
    for day, keys, stats, fields in [
        ("day6",("lr","l2","epochs"),lr,("mean_f1","sd_f1")),
        ("day7",("k","limit"),km,("mean_sil","sd_sil"))]:
        grid = read(day,"grid.csv")
        assert len(grid)==len(stats)
        for r in grid:
            g = stats[tuple(float(r[k]) for k in keys)]
            np.testing.assert_allclose([g["avg"],g["sd"]],[float(r[k]) for k in fields], atol=1e-12)
    peak = max(g["avg"] for g in lr.values())
    choice = min((k for k,g in lr.items() if peak-g["avg"]<=d6["tolerance"]),
                 key=lambda k:(k[2],lr[k]["sd"],-lr[k]["avg"]))
    assert choice == tuple(d6["selected"][k] for k in ("lr","l2","epochs"))
    losses = read("day6","loss.csv")
    classes = []
    for key,g in sorted(lr.items()):
        rate,reg,epochs = key
        checkpoints = [r for r in losses if tuple(float(r[k]) for k in ("lr","l2","epochs"))==key]
        assert len(checkpoints)==5
        classes.append(dict(lr=rate,l2=reg,epochs=int(epochs),selected=key==choice,**g,
            train_ce=mean(float(r["train_ce"]) for r in checkpoints),
            valid_ce=mean(float(r["valid_ce"]) for r in checkpoints)))
    cm = np.asarray(d6["test"]["confusion"])
    assert cm.sum()==d6["test_rows"]
    np.testing.assert_allclose([cm.trace()/cm.sum(),np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))],
                               [d6["test"]["accuracy"],d6["test"]["macro_f1"]])

    for key,group in runs.items():
        km[key]["stable"] = sum(r["stable"]=="True" for r in group.values())
        km[key]["min_size"] = min(int(r["min_size"]) for r in group.values())
    chosen = min((k for k,g in km.items() if g["stable"]==len(seeds) and g["min_size"]>0),
                 key=lambda k:(-km[k]["avg"],km[k]["sd"],k[1],k[0]))
    assert chosen==(d7["selected"]["k"],d7["selected"]["limit"])
    d = data.load_all(str(ROOT/"data"))
    R = data.build_matrix(d["inter"],len(d["users"]),len(d["items"]))
    X = R/(np.linalg.norm(R,axis=1,keepdims=True)+1e-9)
    comparisons, partitions = [], []
    for key,g in sorted(km.items()):
        k,cap = map(int,key)
        labels = {}
        for seed in seeds:
            y,_,sse = cluster.kmeans(X,k,seed=seed,iters=cap)
            old = runs[key][seed]
            np.testing.assert_allclose([sse,cluster.silhouette(X,y)],
                                       [float(old["inertia"]),float(old["silhouette"])],rtol=1e-8)
            labels[seed] = y
        values = []
        for a,b in combinations(seeds,2):
            score = ari(labels[a],labels[b])
            values.append(score)
            comparisons.append(dict(k=k,limit=cap,seed_a=a,seed_b=b,ari=score))
        partitions.append(dict(k=k,limit=cap,selected=key==chosen,**g,
                               mean_ari=mean(values),min_ari=min(values),max_ari=max(values)))
    write("classification.csv",classes)
    write("clustering.csv",partitions)
    write("seed_pairs.csv",comparisons)
    print("Logistic regression:",choice,"mean F1:",round(peak,6))
    print("K-Means:",chosen,"mean silhouette:",round(km[chosen]["avg"],6))
    print("Mean ARI:",round(next(r["mean_ari"] for r in partitions if r["selected"]),6))
    print("OK: 135 fold records, 105 clustering runs, 210 seed pairs")


if __name__ == "__main__":
    main()
