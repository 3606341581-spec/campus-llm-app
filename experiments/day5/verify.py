"""Run from the project root. Default mode tests the current implementation."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path.cwd() / "ml"))
import cluster
import data
import recommend as rec
from supervised import LogisticRegression
from train import _leave_out, metrics


def tiny_cases():
    weights = []
    for copies in [1, 2]:
        X = np.tile([[1.], [0.]], (copies, 1))
        y = np.tile([0, 1], copies)
        model = LogisticRegression(lr=1, epochs=1, l2=0).fit(X, y)
        weights.append(float(model.w_[0, 0]))

    points = np.array([[0.], [2.], [10.]])
    _, center, inertia = cluster.kmeans(points, 1, seed=42)
    with patch.object(cluster, "kmeans", wraps=cluster.kmeans) as spy:
        cluster.choose_k(points, ks=(2, 3), seed=42)
        calls = spy.call_count

    pair = np.array([[1., 1., 0.], [1., 0., 0.]])
    sim = rec.ItemKNN().fit(pair).S_
    np.testing.assert_allclose(sim, [[0, 2**-0.5, 0], [2**-0.5, 0, 0], [0, 0, 0]], atol=1e-8)
    distances = []
    for epochs in [0, 1]:
        m = rec.SocialMF(k=1, epochs=epochs, seed=42, lam=0, alpha=0.6, lr=0.01)
        m.fit(np.zeros((2, 1)), np.array([[0., 1.], [1., 0.]]))
        distances.append(round(float(np.linalg.norm(m.P_[0]-m.P_[1])), 8))
    return dict(weights=weights, center=float(center[0,0]), inertia=float(inertia),
                calls=calls, cosine=round(float(sim[0,1]), 8), distance=distances)


def comparison():
    d = data.load_all()
    X, y, _, _ = data.build_text_matrix(d["texts"])
    a, b = data.train_test_split(list(range(len(y))), 0.25, seed=7)
    model = LogisticRegression(lr=0.5, l2=0.01, epochs=400).fit(X[a], y[a])
    classification = metrics(y[b], model.predict(X[b]))

    n = len(d["users"])
    R = data.build_matrix(d["inter"], n, len(d["items"]))
    features = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    grid = cluster.choose_k(features, seed=42)
    W = np.zeros((n, n), dtype=np.float32)
    for i, j, weight in data.social_edges(d["social"], n):
        W[i,j] = W[j,i] = weight
    train, test = _leave_out(R, seed=42)
    scores = {}
    for alpha in (0., 0.6):
        m = rec.SocialMF(k=16, epochs=40, alpha=alpha, seed=42)
        S = m.fit(train, W).score(train)
        if alpha == 0:
            mf = rec.MF(k=16, epochs=40, seed=42).fit(train)
            np.testing.assert_allclose(S, mf.score(train))
        cold, users = rec.cold_start_users(train, test, S)
        scores[str(alpha)] = dict(p10=round(rec.precision_at_k(train,test,S),6),
            recall10=round(rec.recall_at_k(train,test,S),6), cold_p10=cold, cold_users=users)
    return dict(logreg=classification, grid=[[k,round(s,6),round(float(i),4)] for k,s,i in grid],
                social=scores)


if __name__ == "__main__":
    small = tiny_cases()
    if "--baseline" not in sys.argv:
        np.testing.assert_allclose(small["weights"], [0.25,0.25])
        np.testing.assert_allclose([small["center"],small["inertia"],small["calls"]], [4,56,2])
        assert small["distance"][1] < small["distance"][0]
    print(json.dumps(dict(checks=small, **comparison()), indent=2, allow_nan=False))
