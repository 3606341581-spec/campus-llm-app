"""Separate zero-history stress test, run after the main comparison."""
import numpy as np
from optimize import ROOT, TEST, data, _leave_out, strategies, save


def main():
    d = data.load_all(str(ROOT/"data"))
    n = len(d["users"])
    R = data.build_matrix(d["inter"],n,len(d["items"]))
    W = np.zeros((n,n),dtype=np.float32)
    for a,b,w in data.social_edges(d["social"],n):
        W[a,b]=W[b,a]=w
    dev,test = _leave_out(R,seed=TEST)
    users = np.flatnonzero((dev.sum(axis=1)<3) & (test.sum(axis=1)>0))
    dev[users] = 0
    assert np.all(dev[users]==0) and np.all(test[users].sum(axis=1)==1)
    # Scores of the first three models use no hidden interaction.
    source = strategies(dev,W)
    _,knn = next(source)
    _,popular = next(source)
    _,social = next(source)
    assert np.all(knn[users]==0)
    # Without any social edges, the Friends strategy must use the popularity fallback.
    trial = strategies(dev,np.zeros_like(W))
    next(trial)
    _,base = next(trial)
    _,fallback = next(trial)
    np.testing.assert_array_equal(base,fallback)
    rows = []
    for name,scores in [("Popularity",popular),("Friends",social)]:
        hits = 0
        for i in users:
            top = np.argsort(scores[i])[::-1][:10]
            hits += int(test[i,top].sum())
        rows.append(dict(strategy=name,seed=TEST,users=len(users),hits=hits,
                         p10=hits/(10*len(users)),r10=hits/len(users)))
    save("zero_history.csv",rows)
    print(rows)


if __name__=="__main__":
    main()
