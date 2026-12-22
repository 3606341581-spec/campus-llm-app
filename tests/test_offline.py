"""在进程内模拟断网和恢复，不需要密钥、网络或额外测试依赖。"""
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from app import main

llm = main.llm_client
AD = "代写论文加微信"
OK = {"choices": [{"message": {"content": json.dumps(
    {"label": "normal", "confidence": 0.88, "evidence": ""})}}]}


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.client = llm.LLMClient(backend="local", api_key="secret-test-key")
        engine = patch.dict(main.ENGINE, llm=self.client, audit=[], cache={})
        engine.start()
        self.addCleanup(engine.stop)
        main._warm()

    def publish(self, text):
        return main.publish(main.PublishRequest(text=text))

    def test_default_offline_flow_without_network(self):
        main.ENGINE["llm"] = llm.LLMClient(backend="mock")
        with patch.object(llm.urllib.request, "urlopen",
                          side_effect=AssertionError("unexpected network")) as net:
            self.assertIn("审核记录", main.index())
            self.assertEqual(main.login(main.LoginRequest(user_id="u0218"))["user_id"], "u0218")
            self.assertTrue(self.publish("今晚图书馆自习")["published"])
            self.assertFalse(self.publish(AD)["published"])
            self.assertEqual(main.audit()[-1]["source"], "mock")
            self.assertEqual(len(json.loads(main.recommend("u0218").body)), 10)
            net.assert_not_called()

    def test_timeout_log_and_recovery(self):
        with patch.object(llm, "monotonic", return_value=100) as clock, \
             patch.object(llm, "_post_json", side_effect=[TimeoutError(AD), OK]) as post, \
             self.assertLogs(llm.LOG, "INFO") as logs:
            result = self.publish(AD)
            self.assertFalse(result["published"])
            self.assertEqual(result["source"], "fallback")
            self.assertTrue(main.stats()["llm_cooldown"])
            clock.return_value = 129
            self.assertEqual(self.publish(AD)["source"], "fallback")
            self.assertEqual(post.call_count, 1)
            clock.return_value = 130
            self.assertEqual(self.publish("今晚一起去吃饭")["source"], "model")
            self.assertEqual(post.call_count, 2)
            self.assertFalse(main.stats()["llm_cooldown"])
            self.assertEqual([row["source"] for row in main.audit()],
                             ["fallback", "fallback", "model"])
        output = "\n".join(logs.output)
        self.assertIn("reason=timeout", output)
        self.assertNotIn(AD, output)
        self.assertNotIn("secret-test-key", output)

    def test_recommendation_outage_and_cache(self):
        with patch.object(llm, "_post_json", side_effect=URLError("offline")) as post, \
             self.assertLogs(llm.LOG, "WARNING"):
            items = json.loads(main.recommend("u0218", 10).body)
            self.assertEqual(len(items), 10)
            self.assertTrue(all(item["reason"] for item in items))
            self.assertEqual(post.call_count, 1)
            self.assertEqual(main.stats()["cache_size"], 0)

    def test_network_errors(self):
        for error, reason in [(URLError(TimeoutError()), "timeout"),
                              (ConnectionResetError(), "network"),
                              (HTTPError("https://example.invalid", 503, "down", {}, None), "http_503")]:
            with self.subTest(reason=reason), patch.object(llm, "_post_json", side_effect=error), \
                 self.assertLogs(llm.LOG, "WARNING") as logs:
                result, source = llm.LLMClient(backend="local").moderate_with_source(AD)
                self.assertEqual((result["label"], source), ("ad", "fallback"))
                self.assertIn("reason=" + reason, "\n".join(logs.output))

    def test_timeout_setting(self):
        for invalid in ("0", "nan", "121", "abc"):
            with patch.dict(os.environ, LLM_TIMEOUT_SECONDS=invalid), self.assertRaises(ValueError):
                llm.LLMClient()
        with patch.dict(os.environ, LLM_TIMEOUT_SECONDS="2.5"), \
             patch.object(llm, "_post_json", return_value=OK) as post:
            llm.LLMClient(backend="local").moderate("今晚一起自习")
            self.assertEqual(post.call_args.kwargs["timeout"], 2.5)

    def test_json_failure_is_not_a_network_outage(self):
        with patch.object(llm, "_post_json", return_value={"choices": []}) as post, \
             self.assertLogs(llm.LOG, "WARNING") as logs:
            self.assertEqual(self.publish(AD)["source"], "fallback")
            self.assertEqual(post.call_count, 3)
            self.assertFalse(main.stats()["llm_cooldown"])
            self.assertIn("reason=invalid_response", "\n".join(logs.output))
