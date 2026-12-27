"""Grouped five-fold validation. Run from the repository root with -B."""
import csv
import json
import sys
from itertools import product
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] if (OUT.parents[1]/"ml").exists() else Path.cwd()
sys.path.insert(0, str(ROOT/"ml"))
import data
from supervised import LogisticRegression

SEED = 42
RATES = (0.05, 0.2, 0.5)
PENALTIES = (0.001, 0.01, 0.1)
STEPS = (50, 150, 400)
TOL = 0.005


def encode(train, other):
    X, y, vocab, labels = data.build_text_matrix(train)
    Z = np.zeros((len(other), len(vocab)), dtype=X.dtype)
    for i, row in enumerate(other):
        for c in row["text"]:
            if c in vocab:
                Z[i, vocab[c]] += 1
    t = np.array([labels.index(r["label"]) for r in other])
    assert len(set(t)) == len(labels) == 4
    return X, y, Z, t, labels


def scores(truth, pred):
    cm = np.zeros((4,4), dtype=int)
    np.add.at(cm, (truth, pred), 1)
    f1 = 2*cm.diagonal() / (cm.sum(0)+cm.sum(1))
    return float(np.mean(truth==pred)), float(f1.mean()), cm.tolist()


def ce(prob, y):
    return float(-np.log(np.maximum(prob[np.arange(len(y)), y], 1e-300)).mean())


def one_fold(train, valid, fold, log, history):
    X,y,Z,t,_ = encode(train,valid)
    def record(epoch, model):
        if epoch % 10 and epoch != 1:
            return
        loss = ce(model.predict_proba(X), y)
        objective = loss + model.l2 * np.sum(model.w_**2)/2
        prob = model.predict_proba(Z)
        val = ce(prob,t)
        key = dict(fold=fold, lr=model.lr, l2=model.l2, epochs=epoch)
        history.append(dict(**key, train_ce=round(loss,8), objective=round(float(objective),8),
                            valid_ce=round(val,8)))
        if epoch in STEPS:
            acc,f1,_ = scores(t,prob.argmax(1))
            log.append(dict(**key, train_n=len(y), valid_n=len(t), accuracy=acc, macro_f1=f1))
    for lr,l2 in product(RATES,PENALTIES):
        LogisticRegression(lr=lr,l2=l2,epochs=max(STEPS)).fit(X,y,on_epoch=record)


def save(name, rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = data.load_all(str(ROOT/"data"))["texts"]
    groups = np.random.default_rng(SEED).permutation(sorted({r["text"] for r in rows}))
    reserved = set(groups[:25])
    folds = [set(v) for v in np.array_split(groups[25:], 5)]
    dev = [r for r in rows if r["text"] not in reserved]
    test = [r for r in rows if r["text"] in reserved]
    assert len(groups) == len(reserved)+sum(map(len, folds)) == len(set.union(reserved,*folds))
    log, history = [], []
    for i, valid in enumerate(folds,1):
        a = [r for r in dev if r["text"] not in valid]
        b = [r for r in dev if r["text"] in valid]
        one_fold(a,b,i,log,history)
    grid = []
    for lr,l2,e in product(RATES,PENALTIES,STEPS):
        subset = [r for r in log if (r["lr"],r["l2"],r["epochs"])==(lr,l2,e)]
        assert len(subset)==5
        f = [r["macro_f1"] for r in subset]
        grid.append(dict(lr=lr,l2=l2,epochs=e,mean_f1=float(np.mean(f)),
                         sd_f1=float(np.std(f)),mean_acc=float(np.mean([r["accuracy"] for r in subset]))))
    grid.sort(key=lambda g:-g["mean_f1"])
    near = [g for g in grid if grid[0]["mean_f1"]-g["mean_f1"] <= TOL]
    chosen = min(near,key=lambda g:(g["epochs"],g["sd_f1"],-g["mean_f1"]))
    X,y,Z,t,labels = encode(dev,test)
    model = LogisticRegression(**{k:chosen[k] for k in ("lr","l2","epochs")}).fit(X,y)
    acc,f1,cm = scores(t,model.predict(Z))
    report = dict(seed=SEED, tolerance=TOL, dev_rows=len(dev), test_rows=len(test),
                  groups=[len(reserved)]+list(map(len,folds)), best=grid[0], selected=chosen,
                  test=dict(accuracy=acc,macro_f1=f1,labels=labels,confusion=cm))
    save("search.csv",log)
    save("grid.csv",grid)
    save("loss.csv",history)
    output = json.dumps(report,indent=2,allow_nan=False)
    (OUT/"summary.json").write_text(output+"\n",encoding="utf-8")
    print(output)


if __name__=="__main__":
    main()
