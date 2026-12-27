"""Offline score benchmark. Run from the repository root with Python -B."""
import csv
import sys
from pathlib import Path
from time import perf_counter_ns
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] if (OUT.parents[1]/"ml").exists() else Path.cwd()
sys.path.insert(0,str(ROOT/"ml"))
import data
from recommend import ItemKNN

SIZES = (1, 8, 32, 128, 320)
REPEATS = 200


def original(model, R):
    # Original score from 4a5dc4a. Compute once per batch, not once per user.
    S = model.S_.copy()
    for j in range(S.shape[0]):
        if model.topk < S.shape[0]:
            keep = np.argsort(S[j])[::-1][:model.topk]
            mask = np.zeros(S.shape[0],dtype=bool)
            mask[keep] = True
            S[j,~mask] = 0.0
    return R @ S


def top10(row, interactions):
    order = np.argsort(row)[::-1]
    return order[interactions[order]==0][:10]


def verify(R):
    model = ItemKNN().fit(R)
    expected = original(model,R)
    np.testing.assert_array_equal(model.score(R),expected)
    counts = []
    for size in SIZES:
        ids = np.arange(len(R))[::-1]
        actual = np.vstack([model.score_batch(R,ids[i:i+size]) for i in range(0,len(R),size)])
        np.testing.assert_allclose(actual,expected[ids],rtol=1e-6,atol=1e-6)
        for i,scores in zip(ids,actual):
            np.testing.assert_array_equal(top10(scores,R[i]),top10(expected[i],R[i]))
        counts.append(dict(batch=size,users=len(ids),max_abs=float(abs(actual-expected[ids]).max()),
                           top10_matches=len(ids)))
    np.testing.assert_allclose(model.score_batch(R,[7,3,7]),expected[[7,3,7]],rtol=1e-6,atol=1e-6)
    assert model.score_batch(R,[]).shape==(0,R.shape[1])
    for ids in ([-1],[len(R)],[1.2],[[0]]):
        try:
            model.score_batch(R,ids)
        except (ValueError,IndexError):
            continue
        raise AssertionError(ids)
    for k in (0,1,30,60,90):
        model.topk = k
        np.testing.assert_array_equal(model.score(R),original(model,R))
    model.topk = 30
    model.fit(R[::-1,::-1])
    np.testing.assert_array_equal(model.score(R),original(model,R))
    return counts


def save(name, rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    d=data.load_all(str(ROOT/"data"))
    R=data.build_matrix(d["inter"],len(d["users"]),len(d["items"]))
    checks=verify(R)
    print("PASS: full scores, Top-10, repeated/empty/invalid IDs, topk and refit")
    model=ItemKNN().fit(R)
    rng=np.random.default_rng(42)
    raw,stats=[],[]
    methods = {"original":lambda ids: original(model,R)[ids],
               "reuse":lambda ids: model.score(R)[ids],
               "batch":lambda ids: model.score_batch(R,ids)}
    for size in SIZES:
        samples={key:[] for key in methods}
        for trial in range(-20,REPEATS):
            ids=rng.choice(len(R),size=size,replace=False)
            for key in rng.permutation(list(methods)):
                run=methods[key]
                start=perf_counter_ns()
                result=run(ids)
                ns=perf_counter_ns()-start
                assert result.shape==(size,R.shape[1])
                if trial>=0:
                    samples[key].append(ns)
                    raw.append(dict(batch=size,trial=trial,method=key,ns=ns))
        for key,values in samples.items():
            med,p95=np.percentile(values,[50,95])/1000
            stats.append(dict(batch=size,method=key,n=len(values),p50_us=round(float(med),3),
                              p95_us=round(float(p95),3)))
        print("Batch",size,"P95 us (original / reuse / batch):",*[s["p95_us"] for s in stats[-3:]])
    save("checks.csv",checks)
    save("timings.csv",raw)
    save("summary.csv",stats)


if __name__=="__main__":
    main()
