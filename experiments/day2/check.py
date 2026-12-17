"""Read-only diagnostics. Run from the repository with Python and -B."""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

root = Path.cwd()
sys.path.insert(0, str(root / "ml"))
sys.path.insert(0, str(root / "app"))
os.environ["LLM_BACKEND"] = "mock"
import cluster
import data
import recommend
import supervised
import main as web


def first_weight(copies):
    # Identical empirical distribution, one gradient step from zero.
    x = np.tile([[1.], [0.]], (copies, 1))
    y = np.tile([0, 1], copies)
    model = supervised.LogisticRegression(lr=1, epochs=1, l2=0)
    return float(model.fit(x, y).w_[0, 0])


def friend_distance(epochs):
    # No interactions or L2. Only the social term can change the distance.
    r = np.zeros((2, 1))
    w = np.array([[0., 1.], [1., 0.]])
    model = recommend.SocialMF(k=1, seed=42, epochs=epochs,
                               alpha=0.6, lr=0.01, lam=0).fit(r, w)
    return round(float(np.linalg.norm(model.P_[0] - model.P_[1])), 8)


def inspect():
    x = np.array([[0.], [2.], [10.]])
    _, centers, inertia = cluster.kmeans(x, 1, seed=42)
    with patch.object(cluster, "kmeans", wraps=cluster.kmeans) as spy:
        cluster.choose_k(x, ks=(2, 3), seed=42)
        calls = spy.call_count

    features = data.build_text_matrix([{"text": "aba", "label": "normal"}])
    r = np.array([[1., 1.], [1., 0.]])
    similarity = recommend.ItemKNN().fit(r).S_[0, 1]
    # Directly call the handler in this process. No server or external API.
    web._warm()
    rows = json.loads(web.recommend("u0001", 10).body)
    seen = sum(int(web.R[0, int(row["item_id"][1:]) - 1] > 0) for row in rows)
    return {
        "logreg_first_weight_original_then_doubled": [first_weight(1), first_weight(2)],
        "k1_center_and_inertia": [float(centers[0, 0]), float(inertia)],
        "kmeans_calls_for_two_k_values": calls,
        "friend_distance_before_then_after": [friend_distance(0), friend_distance(1)],
        "itemknn_cosine": round(float(similarity), 8),
        "web_u0001_returned_then_seen": [len(rows), seen],
        "text_aba_counts_and_return_count": [features[0][0].tolist(), len(features)],
    }


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))

