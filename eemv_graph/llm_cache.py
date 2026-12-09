# -*- coding: utf-8 -*-
"""Thread-safe SQLite-cached LLM & Embedding client at temperature=0.0."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sqlite3
import threading
import time
from typing import Any

import httpx
from dotenv import load_dotenv
from json_repair import repair_json
from openai import APIConnectionError, APITimeoutError, BadRequestError, OpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_DB = pathlib.Path(__file__).resolve().parent / "cache" / "llm_cache.sqlite"


def extract_json_robust(text: Any) -> Any:
    if isinstance(text, (dict, list)):
        return text
    if not text or not isinstance(text, str):
        return {}
    s = text.strip()
    start = -1
    for i, c in enumerate(s):
        if c in "{[":
            start = i
            break
    if start == -1:
        return {}
    stack: list[str] = []
    in_str = False
    esc = False
    end = len(s)
    for i in range(start, len(s)):
        c = s[i]
        if esc:
            esc = False
            continue
        if c == "\\":
            esc = True
            continue
        if c == '"':
            in_str = not in_str
            continue
        if not in_str:
            if c in "{[":
                stack.append(c)
            elif c == "}" and stack and stack[-1] == "{":
                stack.pop()
            elif c == "]" and stack and stack[-1] == "[":
                stack.pop()
            if not stack:
                end = i + 1
                break
    core = s[start:end]
    try:
        return json.loads(core)
    except Exception:
        rep = repair_json(core)
        if isinstance(rep, str):
            try:
                return json.loads(rep)
            except Exception:
                return {}
        return rep if isinstance(rep, (dict, list)) else {}


class CachedLLMClient:
    def __init__(self, db_path: pathlib.Path | None = None):
        load_dotenv(ROOT / ".env", override=False)
        api_key = os.getenv("DASHSCOPE_API_KEY")
        base_url = os.getenv("DASHSCOPE_BASE_URL")
        if not api_key or not base_url:
            raise RuntimeError("Missing DASHSCOPE_API_KEY or DASHSCOPE_BASE_URL")
        self.http_client = httpx.Client(trust_env=False, timeout=180.0)
        self.client = OpenAI(api_key=api_key, base_url=base_url, http_client=self.http_client)
        self.db_path = db_path or DEFAULT_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(self.db_path), timeout=60.0, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key TEXT PRIMARY KEY,
                model TEXT,
                stage TEXT,
                prompt_sha256 TEXT,
                content TEXT,
                input_tokens INTEGER,
                output_tokens INTEGER,
                created_at REAL
            )"""
        )
        self.conn.commit()
        self.stats = {"cache_hits": 0, "api_calls": 0, "input_tokens": 0, "output_tokens": 0}

    @staticmethod
    def _make_key(model: str, system_prompt: str, prompt: str, json_mode: bool) -> str:
        payload = json.dumps(
            {"m": model, "t": 0.0, "sys": system_prompt, "p": prompt, "jm": json_mode},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1.5, min=2, max=16),
        retry=retry_if_exception_type((APIConnectionError, APITimeoutError, RateLimitError, ValueError)),
        reraise=True,
    )
    def _create(self, **kwargs: Any) -> Any:
        resp = self.client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content if resp.choices else ""
        if not content or not str(content).strip():
            raise ValueError("Empty LLM response")
        return resp

    def call(
        self,
        *,
        model: str,
        prompt: str,
        system_prompt: str,
        stage: str,
        json_mode: bool = True,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        key = self._make_key(model, system_prompt, prompt, json_mode)
        with self._lock:
            row = self.conn.execute(
                "SELECT content, input_tokens, output_tokens FROM llm_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row is not None:
                self.stats["cache_hits"] += 1
                content = row[0]
                return {
                    "content": content,
                    "parsed": extract_json_robust(content) if json_mode else content,
                    "cached": True,
                }

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "extra_body": {"enable_thinking": False},
        }
        if json_mode and "kimi" not in model.lower():
            kwargs["response_format"] = {"type": "json_object"}

        cur_kwargs = dict(kwargs)
        resp = None
        for _ in range(3):
            try:
                resp = self._create(**cur_kwargs)
                break
            except BadRequestError as bre:
                msg = str(bre).lower()
                if "response_format" in cur_kwargs and "response_format" in msg:
                    cur_kwargs.pop("response_format", None)
                    continue
                if "extra_body" in cur_kwargs and ("enable_thinking" in msg or "thinking" in msg):
                    cur_kwargs.pop("extra_body", None)
                    continue
                raise

        assert resp is not None
        content = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
        psha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO llm_cache (cache_key, model, stage, prompt_sha256, content, input_tokens, output_tokens, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (key, model, stage, psha, content, in_tok, out_tok, time.time()),
            )
            self.conn.commit()
            self.stats["api_calls"] += 1
            self.stats["input_tokens"] += in_tok
            self.stats["output_tokens"] += out_tok

        return {
            "content": content,
            "parsed": extract_json_robust(content) if json_mode else content,
            "cached": False,
        }

    def embed_texts(self, texts: list[str], model: str = "qwen3.7-text-embedding", batch_size: int = 16) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = [t if t.strip() else "空" for t in texts[i : i + batch_size]]
            resp = self.client.embeddings.create(model=model, input=batch)
            # Sort by index to guarantee alignment
            ordered = sorted(resp.data, key=lambda d: d.index)
            vectors.extend([list(d.embedding) for d in ordered])
        return vectors
