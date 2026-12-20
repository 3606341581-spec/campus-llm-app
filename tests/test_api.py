"""离线测试，运行方式见 docs/day03-data-api.md。"""
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import main


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = dict(rec=None, llm=main.llm_client.LLMClient(backend="mock"),
                      cache={}, audit=[])
        override = patch.object(main, "ENGINE", engine)
        override.start()
        cls.addClassCleanup(override.stop)
        cls.client = TestClient(main.app)
        cls.client.__enter__()
        cls.addClassCleanup(cls.client.__exit__, None, None, None)

    def setUp(self):
        main.ENGINE["cache"].clear()
        main.ENGINE["audit"].clear()

    def check_error(self, response, status=422):
        self.assertEqual(response.status_code, status)
        self.assertIsInstance(response.json()["detail"], str)

    def test_login(self):
        result = self.client.post("/api/login", json={"user_id": " u0001 "})
        self.assertEqual(result.json()["user_id"], "u0001")
        self.check_error(self.client.post("/api/login", json={"user_id": "u9999"}), 404)
        for body in [{}, {"user_id": []}, {"user_id": "  "}, {"user_id": 1}]:
            with self.subTest(body=body):
                self.check_error(self.client.post("/api/login", json=body))

    def test_invalid_publish_does_not_reach_moderation(self):
        calls = main.ENGINE["llm"].calls
        for body in [{}, {"text": None}, {"text": 1}, {"text": ["a"]}]:
            with self.subTest(body=body):
                self.check_error(self.client.post("/api/publish", json=body))
        self.check_error(self.client.post("/api/publish", content=b"{",
                                          headers={"Content-Type": "application/json"}))
        self.check_error(self.client.post("/api/publish", json={"text": "  你好  "}), 400)
        self.assertEqual(main.ENGINE["llm"].calls, calls)
        self.assertEqual(self.client.get("/api/audit").json(), [])

    def test_publish_and_audit(self):
        for text, allowed in [("  图书馆自习  ", True), ("代写论文加微信", False)]:
            reply = self.client.post("/api/publish", json={"text": text})
            self.assertEqual(reply.status_code, 200)
            self.assertIs(reply.json()["published"], allowed)
        self.assertEqual(self.client.get("/api/audit").json()[0]["text"], "图书馆自习")
        self.assertEqual(len(self.client.get("/api/audit?limit=1").json()), 1)
        self.assertEqual(len(self.client.get("/api/audit?limit=100").json()), 2)
        for n in (0, -1, 101, "x"):
            with self.subTest(limit=n):
                self.check_error(self.client.get("/api/audit", params={"limit": n}))

    def test_recommend_invalid(self):
        url = "/api/recommend"
        self.check_error(self.client.get(url))
        self.check_error(self.client.get(url, params={"user_id": " "}))
        self.check_error(self.client.get(url, params={"user_id": "u9999"}), 404)
        for k in (0, -1, main.N_I + 1, "x", "1.5"):
            with self.subTest(k=k):
                self.check_error(self.client.get(url, params={"user_id": "u0218", "k": k}))
        self.assertEqual(self.client.get("/api/stats").json()["cache_size"], 0)

    def test_recommend_valid(self):
        for k in (1, 5, 10, 20, main.N_I):
            with self.subTest(k=k):
                response = self.client.get("/api/recommend", params={"user_id": " u0218 ", "k": k})
                self.assertEqual(response.status_code, 200)
                self.assertTrue(0 < len(response.json()) <= k)
                self.assertIn("reason", response.json()[0])
        default = self.client.get("/api/recommend?user_id=u0218")
        self.assertEqual(default.json(), self.client.get("/api/recommend?user_id=u0218&k=10").json())
        self.assertEqual(self.client.get("/api/stats").json()["cache_size"], 5)
