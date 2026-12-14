"""Cliente HTTP compatible con llama.cpp (`llama-server`) y Ollama con salida JSON estricta."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extrae el primer objeto JSON válido de una respuesta textual."""
    text = raw_text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError(f"No se encontró JSON válido en la respuesta: {text[:200]!r}")
    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("El bloque JSON extraído no es un objeto.")
    return parsed


class LocalOpenAIClient:
    """Cliente ligero (stdlib urllib) para /v1/chat/completions de llama-server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8091",
        model: str = "local-model",
        timeout_sec: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int = 768,
    ) -> tuple[dict[str, Any], float]:
        """Envía una petición determinista con esquema JSON y devuelve (objeto, latencia_s)."""
        for attempt in range(2):
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "seed": seed + attempt,
                "max_tokens": max_tokens if attempt == 0 else max(max_tokens, 1024),
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "rubric_eval_response",
                        "strict": True,
                        "schema": json_schema,
                    },
                },
            }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"HTTP {exc.code} desde llama-server: {err_body[:300]}") from exc
            latency = time.perf_counter() - t0
            content = body["choices"][0]["message"]["content"]
            try:
                return extract_json_object(content), latency
            except ValueError:
                if attempt == 1:
                    raise
        raise RuntimeError("Unreachable")
