"""Single-process client for the course gateway. Never follows redirects."""

import json
import os
import ssl
import sys
import time
from collections import deque
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from threading import Lock

HOST = "ftii.llm.actcognitive.org"
MODEL = "bonsai2-27b"


class GatewayError(Exception):
    pass


def tls_context():
    context = ssl.create_default_context()
    # On macOS, python.org builds can ship with an empty OpenSSL trust store.
    if (
        sys.platform == "darwin"
        and not context.cert_store_stats()["x509_ca"]
        and "SSL_CERT_FILE" not in os.environ
        and "SSL_CERT_DIR" not in os.environ
        and Path("/etc/ssl/cert.pem").is_file()
    ):
        context.load_verify_locations(cafile="/etc/ssl/cert.pem")
    return context


class Gateway:
    def __init__(self, key):
        self._key = key
        self._tls = tls_context()
        self._lock = Lock()
        self._calls = deque()

    def complete(self, messages, max_tokens):
        with self._lock:
            now = time.monotonic()
            while self._calls and now - self._calls[0][0] >= 60:
                self._calls.popleft()
            # Reserve UTF-8 bytes plus a margin for the chat template.
            cost = sum(len(m["content"].encode()) for m in messages) + 256 + max_tokens
            if (
                len(self._calls) >= 20
                or sum(n for _, n in self._calls) + cost > 100_000
            ):
                raise GatewayError(
                    "Лимит запросов или токенов. Подождите минуту и повторите."
                )
            self._calls.append((now, cost))
            payload = json.dumps(
                {
                    "model": MODEL,
                    "messages": messages,
                    "temperature": 0,
                    "max_tokens": max_tokens,
                }
            )
            conn = HTTPSConnection(HOST, timeout=60, context=self._tls)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=payload,
                    headers={
                        "Authorization": "Bearer " + self._key,
                        "Content-Type": "application/json",
                    },
                )
                response = conn.getresponse()
                if response.status in (401, 403):
                    raise GatewayError(
                        "Шлюз отклонил доступ. Проверьте ключ и перезапустите сервер."
                    )
                if response.status == 429:
                    raise GatewayError("Лимит учебного шлюза. Повторите через минуту.")
                if response.status != 200:
                    raise GatewayError(f"Учебный шлюз вернул HTTP {response.status}.")
                data = json.loads(response.read(1_000_000))
                choice = data["choices"][0]
                text = choice["message"]["content"]
                usage = {
                    k: data["usage"][k]
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                }
                if (
                    not isinstance(text, str)
                    or not text.strip()
                    or any(type(v) is not int or v < 0 for v in usage.values())
                ):
                    raise ValueError
                return {
                    "choices": [
                        {
                            "message": {"content": text},
                            "finish_reason": choice["finish_reason"],
                        }
                    ],
                    "usage": usage,
                }
            except (OSError, HTTPException) as exc:
                raise GatewayError(
                    f"Нет соединения со шлюзом ({type(exc).__name__})."
                ) from None
            except (
                ValueError,
                KeyError,
                IndexError,
                TypeError,
            ):
                raise GatewayError(
                    "Не удалось получить ответ и расход токенов от шлюза."
                ) from None
            finally:
                conn.close()
