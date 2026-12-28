"""第九天推荐回归，使用仓库数据和离线审核。"""
import json
import unittest
from unittest.mock import patch

import numpy as np

from app import main


class RecommendationTests(unittest.TestCase):
    def setUp(self):
        engine = patch.dict(main.ENGINE, posts=(), cache={}, audit=[],
                            llm=main.llm_client.LLMClient(backend="mock"))
        engine.start()
        self.addCleanup(engine.stop)
        main._warm()

    def feed(self, uid="u0218", k=10):
        return json.loads(main.recommend(uid, k).body)

    def publish(self, text, uid="u0001"):
        return main.publish(main.PublishRequest(text=text, user_id=uid))

    def test_evidence_matches_interactions_and_retained_neighbors(self):
        valid = {(r["user_id"], r["item_id"], r["action"])
                 for r in main.DATA["inter"] if r["is_noise"] == "0"}
        model = main.ENGINE["rec"]
        checked = 0
        for uid in main.USER_IDS:
            for item in self.feed(uid):
                basis = item["basis"]
                if basis["type"] == "unseen":
                    self.assertNotIn("收藏", item["reason"])
                    continue
                ref = basis["history_id"]
                self.assertIn((uid, ref, basis["action"]), valid)
                h, j = int(ref[1:]) - 1, int(item["item_id"][1:]) - 1
                row = model.S_[h]
                self.assertIn(j, np.argsort(row)[::-1][:model.topk])
                self.assertGreater(row[j], 0)
                self.assertEqual(basis["similarity"], round(float(row[j]), 6))
                self.assertIn(main.ITEMS[ref]["title"], item["reason"])
                checked += 1
        self.assertGreater(checked, 0)

    def test_no_verified_history(self):
        with patch.dict(main.HISTORY, {"u0218": {}}):
            self.assertEqual(self.feed(k=1)[0]["basis"], {"type": "unseen"})

    def test_pool_and_cache(self):
        before = self.feed(k=1)
        self.assertIsNone(self.publish("代写论文加微信")["post_id"])
        self.assertEqual(main.stats()["posts"], 0)
        self.assertEqual(self.feed(k=1), before)
        post = self.publish("今晚图书馆自习")
        self.assertTrue(post["published"])
        self.assertEqual(main.stats()["cache_size"], 0)
        self.assertEqual(self.feed("u0001"), [])
        result = self.feed(k=1)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["item_id"], post["post_id"])
        self.assertIsNone(result[0]["score"])
        second = self.publish("明天操场一起跑步", "u0218")
        self.assertEqual(self.feed()[-1]["item_id"], post["post_id"])
        self.assertEqual(self.feed("u0001")[0]["item_id"], second["post_id"])

    def test_publish_during_recommendation(self):
        original = main.explain_item

        def publish_then_explain(*args):
            self.publish("今晚图书馆自习")
            return original(*args)

        with patch.object(main, "explain_item", side_effect=publish_then_explain):
            self.feed(k=1)
        self.assertEqual(main.stats()["cache_size"], 0)
        self.assertEqual(self.feed(k=1)[0]["basis"]["type"], "recent")

    def test_unknown_author_rejected(self):
        with self.assertRaises(main.HTTPException) as error:
            self.publish("今晚图书馆自习", "u9999")
        self.assertEqual(error.exception.status_code, 404)
        self.assertEqual(main.audit(), [])


    def test_explanation_source_and_untrusted_model_reply(self):
        self.assertEqual(self.feed(k=1)[0]["basis"]["source"], "history")
        client = main.llm_client.LLMClient(backend="local")
        with patch.dict(main.ENGINE, llm=client, cache={}), patch.object(
                client, "explain", return_value="你关注了这个作者") as explain:
            item = self.feed(k=1)[0]
            self.assertEqual(item["basis"]["source"], "fallback")
            self.assertNotIn("关注", item["reason"])
            explain.return_value = item["reason"]
            self.assertEqual(self.feed(k=2)[0]["basis"]["source"], "model")

    def test_audit_references_only_approved_posts(self):
        result = self.publish("周末一起去图书馆")
        self.publish("代写论文加微信")
        self.assertIsNotNone(result["post_id"])
        self.assertEqual(main.audit()[0]["post_id"], result["post_id"])
        self.assertIsNone(main.audit()[1]["post_id"])

    def test_batch_ranking_and_no_rescoring(self):
        model = main.ENGINE["rec"]
        reference = model.score(main.R)
        np.testing.assert_array_equal(reference, main.ENGINE["scores"])
        with patch.object(model, "score", side_effect=AssertionError("重新打分")):
            for i, row in enumerate(reference):
                uid = f"u{i+1:04d}"
                ids = [f"i{j+1:04d}" for j in np.argsort(row)[::-1] if not main.R[i, j]]
                self.assertEqual([x["item_id"] for x in self.feed(uid)], ids[:10])
            self.publish("今天晚上图书馆自习")
            self.assertEqual(self.feed()[-1]["basis"]["type"], "recent")

    def test_lru_and_response_encoding(self):
        with patch.object(main, "CACHE_LIMIT", 2):
            first = main.recommend("u0218", 5)
            self.feed(k=10)
            cached = main.recommend("u0218", 5)
            self.assertEqual(first.body, cached.body)
            self.assertEqual(first.headers, cached.headers)
            self.feed(k=20)
            self.assertEqual(list(main.ENGINE["cache"]), ["u0218:5", "u0218:20"])
            stats = main.stats()
            self.assertEqual((stats["hits"], stats["misses"], stats["evictions"]), (1, 3, 1))

    def test_oversize_bypasses_cache(self):
        with patch.object(main, "MAX_CACHE_BYTES", 10):
            self.assertEqual(len(self.feed()), 10)
            self.assertEqual(main.stats()["cache_size"], 0)

    def test_retry_after_unverified_explanation(self):
        client = main.llm_client.LLMClient(backend="local")
        with patch.dict(main.ENGINE, llm=client), patch.object(
                client, "explain", return_value="没有依据的解释") as explain:
            item = self.feed(k=1)[0]
            self.assertEqual(main.stats()["cache_size"], 0)
            explain.return_value = item["reason"]
            self.assertEqual(self.feed(k=1)[0]["basis"]["source"], "model")
            self.assertEqual(main.stats()["cache_size"], 1)
