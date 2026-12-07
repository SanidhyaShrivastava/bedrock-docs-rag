"""Amazon Bedrock clients: Titan Text Embeddings v2 and a chat model through the Converse API.

Credentials come from the normal AWS chain (for example a Bedrock API key in AWS_BEARER_TOKEN_BEDROCK, or ~/.aws).
Nothing is read from or written to this repository."""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass

import boto3
import numpy as np
from botocore.config import Config
from botocore.exceptions import ClientError

REGION = "us-east-1"
EMBED_MODEL = "amazon.titan-embed-text-v2:0"
CHAT_MODELS = {
    "Claude Haiku 4.5": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "Amazon Nova Lite": "us.amazon.nova-lite-v1:0",
}
_RETRYABLE = {"ThrottlingException", "ServiceUnavailableException", "ModelNotReadyException",
              "InternalServerException", "TooManyRequestsException"}


def _client(region: str):
    return boto3.client("bedrock-runtime", region_name=region,
                        config=Config(retries={"max_attempts": 1}, read_timeout=60))


def _with_retries(fn, attempts: int = 6):
    for i in range(attempts):
        try:
            return fn()
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in _RETRYABLE and i < attempts - 1:
                time.sleep(min(20.0, 0.5 * 2 ** i) * (0.5 + random.random()))
                continue
            raise


class TitanEmbedder:
    def __init__(self, dims: int = 512, region: str = REGION):
        self.dims, self.model_id = dims, EMBED_MODEL
        self._c = _client(region)
        self.tokens = 0

    def embed(self, text: str) -> np.ndarray:
        body = json.dumps({"inputText": text[:8000], "dimensions": self.dims, "normalize": True})
        r = _with_retries(lambda: self._c.invoke_model(modelId=self.model_id, body=body))
        out = json.loads(r["body"].read())
        self.tokens += int(out.get("inputTextTokenCount", 0))
        return np.asarray(out["embedding"], dtype=np.float32)


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model_id: str


class ChatModel:
    def __init__(self, model_id: str, region: str = REGION):
        self.model_id = model_id
        self._c = _client(region)

    def complete(self, user: str, system: str, max_tokens: int = 500) -> Reply:
        t0 = time.perf_counter()
        r = _with_retries(lambda: self._c.converse(
            modelId=self.model_id, system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": 0.0}))
        text = "".join(p.get("text", "") for p in r["output"]["message"].get("content", [])).strip()
        u = r.get("usage", {})
        latency = float(r.get("metrics", {}).get("latencyMs", (time.perf_counter() - t0) * 1000))
        return Reply(text, int(u.get("inputTokens", 0)), int(u.get("outputTokens", 0)), latency, self.model_id)
