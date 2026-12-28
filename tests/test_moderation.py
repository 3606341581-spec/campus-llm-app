"""审核结构与发布测试。使用本地替身，不发出网络请求。"""
import json
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from app import main

llm = main.llm_client
TEXT = "代写论文加微信"
AD = {"label": "ad", "confidence": 0.91, "evidence": "代写"}
GOOD = json.dumps(AD)


class ModerationTest(unittest.TestCase):
    def setUp(self):
        self.client = llm.LLMClient(backend="mock")

    def test_json_and_fence(self):
        for raw in (GOOD, "```json\n" + GOOD + "\n```"):
            self.assertEqual(llm.parse_moderation(raw, TEXT), AD)

    def test_invalid_shape(self):
        for raw in (None, "", "invalid", "[]", "null", "{}", GOOD + GOOD,
                    "说明" + GOOD, '{"label":"normal",' + GOOD[1:],
                    json.dumps(dict(AD, extra=True))):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                llm.parse_moderation(raw, TEXT)
        for key in AD:
            partial = AD.copy()
            del partial[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                llm.parse_moderation(json.dumps(partial), TEXT)

    def test_invalid_fields(self):
        for key, values in {
            "label": ["other", ["ad"], None, 1],
            "confidence": [True, False, -0.01, 1.01, "0.8", None,
                           float("nan"), float("inf"), -float("inf")],
            "evidence": [False, [], 1, None],
        }.items():
            for value in values:
                raw = json.dumps({**AD, key: value})
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    llm.parse_moderation(raw, TEXT)

    def test_confidence_endpoints(self):
        for score in (0, 1):
            raw = json.dumps(dict(AD, confidence=score))
            self.assertEqual(llm.parse_moderation(raw, TEXT)["confidence"], score)

    def test_evidence_validation(self):
        with self.assertRaises(ValueError):
            llm.parse_moderation(GOOD, "今晚一起去自习吗")
        with self.assertRaises(ValueError):
            llm.parse_moderation(json.dumps(dict(AD, label="normal")), TEXT)
        raw = json.dumps(dict(AD, evidence="原文没有的内容"))
        evidence = llm.parse_moderation(raw, TEXT)["evidence"]
        self.assertIn(evidence, TEXT)
        self.assertIn("代写", evidence)

    def test_recover_then_stop(self):
        for failures in (0, 1, 2):
            sequence = ["invalid", "{}"][:failures] + [GOOD]
            with patch.object(self.client, "chat", side_effect=sequence) as chat:
                self.assertEqual(self.client.moderate(TEXT), AD)
                self.assertEqual(chat.call_count, failures + 1)

    def test_provider_envelope(self):
        client = llm.LLMClient(backend="local")
        responses = [{"choices": []}, {"choices": [{"message": {"content": None}}]},
                     {"choices": [{"message": {"content": GOOD}}]}]
        with patch.object(llm, "_post_json", side_effect=responses) as post:
            self.assertEqual(client.moderate(TEXT), AD)
            self.assertEqual(post.call_count, 3)

    def test_invalid_json_at_publish(self):
        with patch.dict(main.ENGINE, llm=self.client, audit=[]):
            with patch.object(self.client, "chat", return_value="invalid") as chat:
                result = main.publish(main.PublishRequest(text=TEXT))
                self.assertEqual(chat.call_count, 3)
                self.assertFalse(result["published"])
                self.assertEqual(result["audit"]["label"], "ad")
                self.assertIn("代写", result["audit"]["evidence"])
                self.assertEqual(len(main.ENGINE["audit"]), 1)

    def test_invalid_fallback(self):
        with patch.dict(main.ENGINE, llm=self.client, audit=[]):
            with patch.object(self.client, "_mock", return_value="{}"):
                with self.assertRaises(HTTPException) as caught:
                    main.publish(main.PublishRequest(text=TEXT))
                self.assertEqual(caught.exception.status_code, 503)
                self.assertEqual(main.ENGINE["audit"], [])
