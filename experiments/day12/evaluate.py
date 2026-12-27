"""Offline Top-10 comparison. Run from the repository root."""
import csv
import sys
from pathlib import Path
from statistics import mean, pstdev
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] if (OUT.parents[1]/"ml").exists() else Path.cwd()
sys.path.insert(0,str(ROOT/"ml"))
import data
import recommend as rec
from train import _leave_out

SEEDS = (42,7,17,27,52)
PARAMS = dict(k=16, epochs=40, lr=0.01, lam=0.05, seed=42)


def save(name, rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def diversify(ranked, categories):
    # Within the first 15 candidates, allow three per category, then backfill.
    kept, skipped, counts = [], [], {}
    for j in ranked[:15]:
        c = categories[j]
        if counts.get(c,0) < 3:
            kept.append(j)
            counts[c] = counts.get(c,0)+1
        else:
            skipped.append(j)
    return (kept+skipped)[:10]


def metrics(top, cats, surprise):
    _,counts = np.unique(cats[top],return_counts=True)
    # Ordered and unordered pairs have the same different-category fraction.
    n = len(top)
    ild = 1 - float(sum(counts*(counts-1)))/(n*(n-1))
    return len(counts),ild,float(surprise[top].mean())


def evaluate(name, scores, train, test, seed, cats, items, details):
    surprise = -np.log2((train.sum(0,dtype=float)+1)/(len(train)+2))
    shown = set()
    users = []
    for i,order in enumerate(np.argsort(scores,axis=1)[:,::-1]):
        ranked = order[train[i,order]==0]
        top = diversify(ranked,cats) if name=="Rerank" else ranked[:10].tolist()
        assert len(set(top))==len(top)==10 and not train[i,top].any()
        shown.update(top)
        count,ild,nov = metrics(top,cats,surprise)
        users.append(dict(split=seed,model=name,user=f"u{i+1:04d}",
            hits=int(test[i,top].sum()),categories=count,ild=ild,novelty_bits=nov,
            top10=" ".join(items[j] for j in top)))
    details.extend(users)
    hits = sum(r["hits"] for r in users)
    return dict(split=seed,model=name,p10=hits/(len(users)*10),r10=hits/int(test.sum()),
                categories=mean(r["categories"] for r in users),
                ild=mean(r["ild"] for r in users),novelty_bits=mean(r["novelty_bits"] for r in users),
                coverage=len(shown)/len(items))


def main():
    assert metrics([0,1,2],np.array([0,0,0]),np.ones(3))==(1,0.,1.)
    assert metrics([0,1,2],np.arange(3),np.ones(3))==(3,1.,1.)
    assert diversify(range(15),np.zeros(15))==list(range(10))
    d = data.load_all(str(ROOT/"data"))
    items = sorted(r["item_id"] for r in d["items"])
    lookup = {r["item_id"]:r["category"] for r in d["items"]}
    cats = np.array([lookup[j] for j in items])
    n = len(d["users"])
    R = data.build_matrix(d["inter"],n,len(items))
    W = np.zeros((n,n),dtype=np.float32)
    for a,b,w in data.social_edges(d["social"],n):
        W[a,b]=W[b,a]=w
    with (ROOT/"experiments/day9/runs.csv").open(encoding="utf-8-sig") as f:
        old = {(int(r["split"]),r["model"]):r for r in csv.DictReader(f)}
    runs, details, summary = [], [], []
    for seed in SEEDS:
        train,test = _leave_out(R,seed=seed)
        assert np.array_equal(train+test,R) and not (train*test).any()
        knn = rec.ItemKNN(topk=30).fit(train).score(train)
        models = dict(Popularity=rec.Popularity().fit(train).score(train),ItemKNN=knn,
                      MF=rec.MF(**PARAMS).fit(train).score(train),
                      SocialMF=rec.SocialMF(**PARAMS,alpha=0.6).fit(train,W).score(train),
                      Rerank=knn)
        for name,scores in models.items():
            row = evaluate(name,scores,train,test,seed,cats,items,details)
            if name in ("ItemKNN","MF","SocialMF"):
                ref = old[seed,"Fixed" if name=="SocialMF" else name]
                for key in ("p10","r10"):
                    assert abs(row[key]-float(ref[key]))<1e-6
            runs.append(row)
        print("Checked split",seed,flush=True)
    for name in models:
        group = [r for r in runs if r["model"]==name]
        result = dict(model=name)
        for key in ("p10","r10","categories","ild","novelty_bits","coverage"):
            values = [r[key] for r in group]
            result[key] = round(mean(values),7)
            result[key+"_sd"] = round(pstdev(values),7)
        summary.append(result)
        print(name,"P@10",result["p10"],"ILD",result["ild"],"bits",result["novelty_bits"])
    save("runs.csv",runs)
    save("lists.csv",details)
    save("summary.csv",summary)


if __name__=="__main__":
    main()
