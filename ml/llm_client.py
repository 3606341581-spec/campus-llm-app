"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM / Ollama 部署的开源模型(Qwen2.5-7B-Instruct 等)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx
"""
import json
import logging
from http.client import HTTPException
from time import monotonic
import os
import re
import urllib.error
import urllib.request

LOG = logging.getLogger(__name__)
COOLDOWN = 30


class _Offline(Exception):
    """传输故障由业务层接管，避免重复请求失联的模型。"""


PROFILES = {
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

# 离线分类和证据定位使用相同规则，顺序决定多类同时命中时的优先级。
RULES = {
    "ad": re.compile(r"微信|代写|刷单|返利|招(?:募)?代理|(?:低价)?出售.{0,16}答案"),
    "abuse": re.compile(r"脑子|笑死|滚|丢人|也配|不配|傻逼|蠢货"),
    "privacy": re.compile(r"身份证|手机号|住址|家庭地址|钥匙.{0,8}(?:配了|随便进)"),
}


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def extract_evidence(text, label, proposed=""):
    """优先保留可核对的模型片段，否则围绕同类命中词截取原文。"""
    rule = RULES.get(label) if isinstance(label, str) else None
    if rule is None:
        return ""
    match = rule.search(text)
    if isinstance(proposed, str) and proposed.strip() and proposed in text:
        if match is None or rule.search(proposed):
            return proposed
    if match is None:
        return ""
    return text[max(0, match.start() - 6):match.end() + 6]


MAX_ATTEMPTS = 3  # 首次请求 + 最多两次格式重试


class ModerationUnavailable(RuntimeError):
    """在线输出与本地规则均无法给出有效审核结果。"""


def _unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("重复字段")
        obj[key] = value
    return obj


def parse_moderation(raw, text):
    """只接受单个审核对象。允许完整的 Markdown JSON 代码块。"""
    if not isinstance(raw, str):
        raise ValueError("审核响应必须是文本")
    raw = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.I | re.S)
    obj = json.loads(fenced.group(1) if fenced else raw, object_pairs_hook=_unique_fields)
    if not isinstance(obj, dict) or set(obj) != {"label", "confidence", "evidence"}:
        raise ValueError("审核字段不完整或存在多余字段")
    label, score, evidence = obj["label"], obj["confidence"], obj["evidence"]
    if not isinstance(label, str) or label not in ("normal", *RULES):
        raise ValueError("未知审核标签")
    # bool 是 int 的子类，必须排除；连写比较也会拒绝 NaN 和无穷大。
    if type(score) not in (int, float) or not 0 <= score <= 1:
        raise ValueError("置信度不合法")
    if not isinstance(evidence, str) or (label == "normal" and evidence != ""):
        raise ValueError("证据格式与标签不符")
    evidence = extract_evidence(text, label, evidence)
    if label != "normal" and not evidence:
        raise ValueError("缺少可回溯的原文证据")
    return {"label": label, "confidence": float(score), "evidence": evidence}


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        default_url, default_model = PROFILES.get(self.backend, PROFILES["mock"] if "mock" in PROFILES else PROFILES["local"])
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.calls = 0
        self.timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "5"))
        if not 0 < self.timeout <= 120:
            raise ValueError("LLM_TIMEOUT_SECONDS 应大于 0 且不超过 120")
        self._resume_at = 0.0

    @property
    def cooling_down(self):
        return monotonic() < self._resume_at

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512, *, strict_response=False):
        self.calls += 1
        if self.backend == "mock":
            return self._mock(messages)
        if self.cooling_down:
            if strict_response:
                raise _Offline("cooldown")
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            data = _post_json(f"{self.base_url}/chat/completions", payload, self.api_key, timeout=self.timeout)
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("响应缺少文本")
            return content
        except (KeyError, IndexError, TypeError, ValueError, RecursionError) as exc:
            if strict_response:
                raise ValueError("模型响应结构无效") from exc
            LOG.warning("llm_fallback task=explain reason=invalid_response")
            return self._mock(messages)
        except (OSError, HTTPException) as exc:
            # 日志仅记录故障类别，不写入原文、网址、密钥或异常正文。
            reason = "timeout" if isinstance(getattr(exc, "reason", exc), TimeoutError) else "network"
            if isinstance(exc, urllib.error.HTTPError):
                reason = "http_" + str(exc.code)
            self._resume_at = monotonic() + COOLDOWN
            LOG.warning("llm_offline reason=%s cooldown_s=%d", reason, COOLDOWN)
            if strict_response:
                raise _Offline(reason) from exc
            return self._mock(messages)

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        label = next((name for name, rule in RULES.items() if rule.search(text)), "normal")
        return json.dumps({"label": label, "confidence": 0.62,
                           "evidence": extract_evidence(text, label)})

    # ---------- 业务方法 ----------
    def moderate(self, text):
        """输出严格 JSON: label / confidence / evidence。"""
        return self.moderate_with_source(text)[0]

    def moderate_with_source(self, text):
        """来源随本次请求返回，避免并发审核互相覆盖。"""
        instruction = (
            "审核校园帖子。仅返回一个 JSON 对象，恰好包含 label、confidence、evidence。"
            "label 只能是 normal、ad、abuse 或 privacy，confidence 是 0 到 1 的数值。"
            "normal 的 evidence 必须为空字符串，其他标签须引用含判定依据的连续原文。"
        )
        messages = [{"role": "system", "content": instruction},
                    {"role": "user", "content": text}]
        reason = "invalid_response"
        for attempt in range(MAX_ATTEMPTS):
            try:
                raw = self.chat(messages, temperature=0.0, strict_response=True)
                result = parse_moderation(raw, text)
                LOG.info("moderation_ok source=%s attempt=%d", "mock" if self.backend == "mock" else "model", attempt + 1)
                return result, "mock" if self.backend == "mock" else "model"
            except _Offline as exc:
                reason = str(exc)
                break
            except (ValueError, RecursionError):
                LOG.warning("moderation_invalid attempt=%d", attempt + 1)
                if attempt == 0:
                    messages[0] = {"role": "system", "content": instruction +
                                   "上次格式或证据不合格，请重新判断，不要附带解释。"}
        # 不能把解析失败直接当成正常。离线输出也必须通过同一套检查。
        try:
            result = parse_moderation(self._mock(messages), text)
            LOG.warning("moderation_fallback reason=%s", reason)
            return result, "fallback"
        except (ValueError, RecursionError) as exc:
            LOG.error("moderation_unavailable reason=%s", reason)
            raise ModerationUnavailable("审核结果不可用") from exc

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')