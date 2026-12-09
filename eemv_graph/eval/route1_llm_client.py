# -*- coding: utf-8 -*-
"""Isolated Route-1 SQLite-cached LLM client preserving full response provenance.

Uses cache/llm_cache_v4_4_route1.sqlite (never touches legacy llm_cache.sqlite).
Strictly enforces model naming rules:
- Exact third-family identifier: 'kimi-k3.1-pro' (no 'kimi/' prefix)
- Never permits 'glm-5.4' (to preserve family isolation from question generator glm-5.2)
"""
from __future__ import annotations

import datetime as dt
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
from openai import APIConnectionError, APITimeoutError, BadRequestError, OpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from eemv_graph.eval.qa_scorer import ABSTAIN_PHRASES, QA_SYSTEM_PROMPT, QA_USER_PROMPT
from eemv_graph.llm_cache import extract_json_robust

ROOT = pathlib.Path(__file__).resolve().parents[2]
EEMV_DIR = ROOT / "eemv_graph"
ROUTE1_DB = EEMV_DIR / "cache" / "llm_cache_v4_4_route1.sqlite"

ALLOWED_MODELS = {"deepseek-v4.1-flash", "qwen3.7-flash", "kimi-k3.1-pro"}


def validate_model_name(model: str) -> None:
    if model.startswith("kimi/"):
        raise ValueError(f"Forbidden model prefix 'kimi/': use exact identifier 'kimi-k3.1-pro', got {model!r}")
    if "glm-5.4" in model.lower():
        raise ValueError(f"Forbidden model {model!r}: must isolate from glm-5.x generator family")
    if model not in ALLOWED_MODELS:
        raise ValueError(f"Unexpected model {model!r}; allowed={sorted(ALLOWED_MODELS)}")


class Route1CachedLLMClient:
    """Thread-safe SQLite-cached OpenAI-compatible client with full response metadata logging."""

    def __init__(self, db_path: pathlib.Path | None = None, max_new_calls: int | None = None):
        load_dotenv(ROOT / ".env", override=False)
        api_key = os.getenv("DASHSCOPE_API_KEY")
        base_url = os.getenv("DASHSCOPE_BASE_URL")
        if not api_key or not base_url:
            raise RuntimeError("Missing DASHSCOPE_API_KEY or DASHSCOPE_BASE_URL")
        self.base_url = base_url
        self.http_client = httpx.Client(trust_env=False, timeout=240.0)
        self.client = OpenAI(api_key=api_key, base_url=base_url, http_client=self.http_client)
        self.db_path = db_path or ROUTE1_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_new_calls = max_new_calls
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(self.db_path), timeout=60.0, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS llm_cache_route1 (
                cache_key TEXT PRIMARY KEY,
                request_model TEXT,
                response_model TEXT,
                system_fingerprint TEXT,
                finish_reason TEXT,
                stage TEXT,
                prompt_sha256 TEXT,
                content TEXT,
                input_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER,
                latency_ms REAL,
                created_at REAL,
                created_iso TEXT,
                raw_metadata_json TEXT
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
        max_tokens: int = 600,
    ) -> dict[str, Any]:
        validate_model_name(model)
        key = self._make_key(model, system_prompt, prompt, json_mode)
        with self._lock:
            row = self.conn.execute(
                """SELECT content, response_model, system_fingerprint, finish_reason,
                          input_tokens, output_tokens, total_tokens, latency_ms, created_iso, raw_metadata_json
                   FROM llm_cache_route1 WHERE cache_key = ?""",
                (key,),
            ).fetchone()
            if row is not None:
                self.stats["cache_hits"] += 1
                content = row[0]
                return {
                    "content": content,
                    "parsed": extract_json_robust(content) if json_mode else content,
                    "cached": True,
                    "request_model": model,
                    "response_model": row[1],
                    "system_fingerprint": row[2],
                    "finish_reason": row[3],
                    "input_tokens": int(row[4] or 0),
                    "output_tokens": int(row[5] or 0),
                    "total_tokens": int(row[6] or 0),
                    "latency_ms": float(row[7] or 0.0),
                    "created_iso": row[8],
                }
            if self.max_new_calls is not None and self.stats["api_calls"] >= self.max_new_calls:
                raise RuntimeError(f"Safety cap reached: max_new_calls={self.max_new_calls}")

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
        t0 = time.perf_counter()
        for _ in range(3):
            try:
                resp = self._create(**cur_kwargs)
                break
            except BadRequestError as bre:
                msg = str(bre).lower()
                if "response_format" in cur_kwargs and "response_format" in msg:
                    cur_kwargs.pop("response_format", None)
                    continue
                if "extra_body" in cur_kwargs and ("enable_thinking" in msg or "thinking" in msg or "extra" in msg):
                    cur_kwargs.pop("extra_body", None)
                    continue
                raise
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        assert resp is not None
        choice = resp.choices[0]
        content = choice.message.content or ""
        resp_model = getattr(resp, "model", None)
        sys_fp = getattr(resp, "system_fingerprint", None)
        finish_reason = getattr(choice, "finish_reason", None)
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
        tot_tok = int(getattr(usage, "total_tokens", in_tok + out_tok) or (in_tok + out_tok)) if usage else (in_tok + out_tok)

        now_ts = time.time()
        now_iso = dt.datetime.fromtimestamp(now_ts, tz=dt.timezone.utc).isoformat()
        psha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        raw_meta = {
            "id": getattr(resp, "id", None),
            "model": resp_model,
            "system_fingerprint": sys_fp,
            "created": getattr(resp, "created", None),
            "finish_reason": finish_reason,
            "request_kwargs_used": {k: v for k, v in cur_kwargs.items() if k != "messages"},
            "usage": {
                "prompt_tokens": in_tok,
                "completion_tokens": out_tok,
                "total_tokens": tot_tok,
            },
        }
        raw_meta_str = json.dumps(raw_meta, ensure_ascii=False)

        with self._lock:
            self.conn.execute(
                """INSERT OR REPLACE INTO llm_cache_route1
                   (cache_key, request_model, response_model, system_fingerprint, finish_reason,
                    stage, prompt_sha256, content, input_tokens, output_tokens, total_tokens,
                    latency_ms, created_at, created_iso, raw_metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    key, model, resp_model, sys_fp, finish_reason,
                    stage, psha, content, in_tok, out_tok, tot_tok,
                    latency_ms, now_ts, now_iso, raw_meta_str,
                ),
            )
            self.conn.commit()
            self.stats["api_calls"] += 1
            self.stats["input_tokens"] += in_tok
            self.stats["output_tokens"] += out_tok

        return {
            "content": content,
            "parsed": extract_json_robust(content) if json_mode else content,
            "cached": False,
            "request_model": model,
            "response_model": resp_model,
            "system_fingerprint": sys_fp,
            "finish_reason": finish_reason,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "latency_ms": latency_ms,
            "created_iso": now_iso,
        }


def generate_qa_answer_tracked(
    client: Route1CachedLLMClient,
    model: str,
    question: str,
    context: str,
    stage: str = "qa_gen_route1",
) -> dict[str, Any]:
    prompt = QA_USER_PROMPT.format(
        context=context if context.strip() else "（无检索上下文）",
        question=question,
    )
    resp = client.call(
        model=model,
        prompt=prompt,
        system_prompt=QA_SYSTEM_PROMPT,
        stage=stage,
        json_mode=True,
        max_tokens=600,
    )
    parsed = resp["parsed"]
    json_ok = isinstance(parsed, dict) and any(k in parsed for k in ("answer", "abstained", "final_number"))
    pdict = parsed if isinstance(parsed, dict) else {}
    ans = str(pdict.get("answer") or "").strip()
    if not ans and not json_ok:
        # Fallback if a reader failed to emit valid JSON wrapper
        ans = str(resp["content"] or "").strip()
    abstained = bool(pdict.get("abstained", False)) or any(k in ans for k in ABSTAIN_PHRASES)
    return {
        "answer": ans,
        "final_number": pdict.get("final_number"),
        "final_unit": str(pdict.get("final_unit") or "").strip(),
        "abstained": abstained,
        "prompt_chars": len(prompt),
        "json_parsed_ok": json_ok,
        "request_model": resp["request_model"],
        "response_model": resp["response_model"],
        "system_fingerprint": resp["system_fingerprint"],
        "finish_reason": resp["finish_reason"],
        "input_tokens": resp["input_tokens"],
        "output_tokens": resp["output_tokens"],
        "total_tokens": resp["total_tokens"],
        "latency_ms": resp["latency_ms"],
        "cached": resp["cached"],
        "created_iso": resp["created_iso"],
    }

