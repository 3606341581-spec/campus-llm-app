"""Cold-start experiments. Run from the project root."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] if (OUT.parents[1]/"ml").exists() else Path.cwd()
sys.path.insert(0, str(ROOT/"ml"))
import data
import recommend as rec
from train import _leave_out

TEST = 20261225
VALID = (11, 23, 37)
ALPHAS = (0.0, 0.2, 0.6, 1.2)


def normalize(x):
    return x / np.maximum(x.max(axis=1,keepdims=True),1e-9)


def strategies(R,W):
    knn = rec.ItemKNN(topk=30).fit(R).score(R)
    pop = rec.Popularity().fit(R).score(R)
    # Each friend contributes a total vote proportional to the edge weight.
    friends = W @ (R / np.maximum(R.sum(axis=1,keepdims=True),1))
    social = np.where(friends.max(axis=1,keepdims=True)>0,friends,pop)
    yield "ItemKNN", knn
    yield "Popularity", pop
    yield "Friends", social
    for weight in (0.25,0.5,0.75):
        yield f"Blend_{weight}", (1-weight)*normalize(knn)+weight*normalize(social)
    for alpha in ALPHAS:
        m = rec.SocialMF(k=16,epochs=40,seed=42,alpha=alpha).fit(R,W)
        yield f"SocialMF_{alpha}", m.score(R)


def evaluate(R,T,W,split,stage,details):
    assert not np.any(R*T)
    cold = R.sum(axis=1)<3
    n, positives = int(cold.sum()), int(T[cold].sum())
    output = []
    for name,S in strategies(R,W):
        assert np.isfinite(S).all()
        if name=="ItemKNN":
            base = S
        # Only change ranking for users with fewer than three interactions.
        scores = np.where(cold[:,None],S,base)
        hits = np.zeros(len(R),int)
        for i in np.flatnonzero(cold):
            order = np.argsort(scores[i])[::-1]
            top = order[R[i,order]==0][:10]
            assert len(top)==10
            hits[i] = int(T[i,top].sum())
            if stage=="test":
                fmt = lambda ids: " ".join(f"i{j+1:04d}" for j in ids)
                details.append(dict(strategy=name,user=f"u{i+1:04d}",train_n=int(R[i].sum()),
                    held_out=fmt(np.flatnonzero(T[i])),top10=fmt(top),hits=int(hits[i])))
        h = int(hits.sum())
        cp = h/(10*n)
        assert np.isclose(rec.cold_start_users(R,T,scores)[0],cp)
        output.append(dict(stage=stage,seed=split,strategy=name,cold_users=n,
            testable=int((T[cold].sum(axis=1)>0).sum()),positives=positives,hits=h,
            cold_p10=cp,cold_r10=h/positives,
            overall_p10=round(rec.precision_at_k(R,T,scores),6),
            overall_r10=round(rec.recall_at_k(R,T,scores),6)))
    return output


def save(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    d = data.load_all(str(ROOT/"data"))
    n = len(d["users"])
    R = data.build_matrix(d["inter"],n,len(d["items"]))
    W = np.zeros((n,n),dtype=np.float32)
    for a,b,w in data.social_edges(d["social"],n):
        W[a,b]=W[b,a]=w
    dev,test = _leave_out(R,seed=TEST)
    assert np.array_equal(dev+test,R)
    validation,details = [],[]
    for seed in VALID:
        train,val = _leave_out(dev,seed=seed)
        assert np.array_equal(train+val,dev) and not np.any(val*test)
        validation.extend(evaluate(train,val,W,seed,"validation",details))
        print("Validation completed",seed,flush=True)
    names = list(dict.fromkeys(r["strategy"] for r in validation))
    means = {name:mean(r["cold_p10"] for r in validation if r["strategy"]==name) for name in names}
    # Python max keeps the first strategy in case of ties.
    chosen = max(names,key=means.get)
    alpha_choice = max((k for k in names if k.startswith("SocialMF")),key=means.get)
    results = evaluate(dev,test,W,TEST,"test",details)
    save("validation.csv",validation)
    save("test.csv",results)
    save("cold_users.csv",details)
    summary = dict(validation_seeds=VALID,test_seed=TEST,model_seed=42,
                   validation_mean_p10=means,selected=chosen,selected_social=alpha_choice,
                   final=next(r for r in results if r["strategy"]==chosen))
    text = json.dumps(summary,indent=2,allow_nan=False)
    (OUT/"summary.json").write_text(text+"\n",encoding="utf-8")
    print(text)


if __name__=="__main__":
    main()
