"""Multi-LLM router for analogy-bench (Offline Math / :8000 Local OpenAI-Compatible / Gemini API / OpenCode CLI)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / ".analogy-config.json"

DEFAULTS: dict[str, Any] = {
    "provider": "offline_structural",
    "local8000Url": "http://127.0.0.1:8000/v1",
    "local8000Model": "",
    "local8000Key": "",
    "intervened8000Url": "",
    "intervened8000Model": "",
    "geminiModel": "gemini-2.5-flash",
    "geminiKey": "",
    "openaiModel": "gpt-4o-mini",
    "openaiKey": "",
    "opencodeModel": "opencode/hy4-flash-free",
}

_LOGS: list[dict[str, Any]] = []


def _add_log(entry: dict[str, Any]) -> None:
    _LOGS.insert(0, {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **entry})
    if len(_LOGS) > 50:
        del _LOGS[50:]


def get_logs() -> list[dict[str, Any]]:
    return list(_LOGS)


def _load_raw_config() -> dict[str, Any]:
    if CONFIG_PATH.exists():
        try:
            return {**DEFAULTS, **json.loads(CONFIG_PATH.read_text(encoding="utf-8"))}
        except Exception:
            pass
    return dict(DEFAULTS)


def get_config(masked: bool = True) -> dict[str, Any]:
    c = _load_raw_config()
    if not masked:
        return c
    return {
        "provider": c["provider"],
        "local8000Url": c["local8000Url"],
        "local8000Model": c["local8000Model"],
        "hasLocal8000Key": bool(c.get("local8000Key")),
        "intervened8000Url": c.get("intervened8000Url", ""),
        "intervened8000Model": c.get("intervened8000Model", ""),
        "geminiModel": c["geminiModel"],
        "hasGeminiKey": bool(c.get("geminiKey") or os.environ.get("GEMINI_API_KEY")),
        "openaiModel": c.get("openaiModel", "gpt-4o-mini"),
        "hasOpenaiKey": bool(c.get("openaiKey") or os.environ.get("OPENAI_API_KEY")),
        "opencodeModel": c["opencodeModel"],
    }


def save_config(patch: dict[str, Any]) -> dict[str, Any]:
    cur = _load_raw_config()
    for k in (
        "provider",
        "local8000Url",
        "local8000Model",
        "intervened8000Url",
        "intervened8000Model",
        "geminiModel",
        "openaiModel",
        "opencodeModel",
    ):
        if k in patch and patch[k] is not None:
            cur[k] = str(patch[k])
    if patch.get("local8000Key"):
        cur["local8000Key"] = str(patch["local8000Key"])
    if patch.get("geminiKey"):
        cur["geminiKey"] = str(patch["geminiKey"])
    if patch.get("openaiKey"):
        cur["openaiKey"] = str(patch["openaiKey"])
    CONFIG_PATH.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    return get_config(masked=True)


def _probe_openai(url_base: str, timeout: float = 1.2) -> tuple[bool, list[str]]:
    if not url_base:
        return False, []
    url = url_base.rstrip("/") + "/models"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                models = [m.get("id") or m.get("name") for m in (data.get("data") or data.get("models") or [])]
                return True, [m for m in models if m]
    except Exception:
        pass
    return False, []


def probe_all() -> dict[str, Any]:
    c = _load_raw_config()
    local_ok, local_models = _probe_openai(c["local8000Url"])
    interv_ok, interv_models = _probe_openai(c.get("intervened8000Url", ""))
    gemini_ok = bool(c.get("geminiKey") or os.environ.get("GEMINI_API_KEY"))
    openai_ok = bool(c.get("openaiKey") or os.environ.get("OPENAI_API_KEY"))
    opencode_bin = shutil.which("opencode.cmd") or shutil.which("opencode")
    opencode_ok = opencode_bin is not None

    prov = c.get("provider", "offline_structural")
    if prov == "auto":
        active = (
            "local8000" if local_ok
            else "gemini" if gemini_ok
            else "openai" if openai_ok
            else "opencode" if opencode_ok
            else "offline_structural"
        )
    else:
        active = prov

    return {
        "activeProvider": active,
        "offline_structural": {"available": True, "model": "pure-math-kl-uot"},
        "local8000": {"available": local_ok, "url": c["local8000Url"], "models": local_models},
        "intervened8000": {"available": interv_ok, "url": c.get("intervened8000Url", ""), "models": interv_models},
        "gemini": {"available": gemini_ok, "model": c["geminiModel"]},
        "openai": {"available": openai_ok, "model": c.get("openaiModel", "gpt-4o-mini")},
        "opencode": {"available": opencode_ok, "model": c["opencodeModel"]},
    }


def _ask_openai(prompt: str, url_base: str, model: str, api_key: str, timeout: float = 35.0) -> tuple[str, str]:
    base = url_base.rstrip("/")
    mdl = model
    if not mdl:
        ok, models = _probe_openai(base, timeout=2.0)
        mdl = models[0] if (ok and models) else "default"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = json.dumps({"model": mdl, "messages": [{"role": "user", "content": prompt}], "temperature": 0.4}).encode("utf-8")
    req = urllib.request.Request(base + "/chat/completions", data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        return text, mdl


def _ask_gemini(prompt: str, c: dict[str, Any], timeout: float = 35.0) -> tuple[str, str]:
    key = c.get("geminiKey") or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Gemini API key not configured")
    mdl = c.get("geminiModel") or "gemini-2.5-flash"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={key}"
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        return text, mdl


def _ask_opencode(prompt: str, c: dict[str, Any], timeout: float = 90.0) -> tuple[str, str]:
    opencode_bin = shutil.which("opencode.cmd") or shutil.which("opencode")
    if not opencode_bin:
        raise RuntimeError("opencode CLI not found on PATH")
    mdl = c.get("opencodeModel") or "opencode/hy4-flash-free"
    proc = subprocess.run(
        [opencode_bin, "run", "-m", mdl],
        input=prompt,
        text=True,
        capture_output=True,
        timeout=timeout,
        encoding="utf-8",
        errors="ignore",
    )
    out = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", proc.stdout or "").strip()
    if proc.returncode != 0 and not out:
        raise RuntimeError((proc.stderr or "")[-300:] or f"opencode exit {proc.returncode}")
    return out, mdl


def ask_llm(prompt: str, provider: str | None = None, timeout: float = 90.0) -> dict[str, Any]:
    c = _load_raw_config()
    prov = provider or c.get("provider", "offline_structural")
    if prov == "auto":
        prov = probe_all()["activeProvider"]
    t0 = time.perf_counter()
    try:
        if prov == "local8000":
            text, mdl = _ask_openai(prompt, c["local8000Url"], c["local8000Model"], c.get("local8000Key", ""), timeout)
        elif prov == "intervened8000":
            text, mdl = _ask_openai(prompt, c["intervened8000Url"], c["intervened8000Model"], c.get("local8000Key", ""), timeout)
        elif prov == "gemini":
            text, mdl = _ask_gemini(prompt, c, timeout)
        elif prov == "openai":
            key = c.get("openaiKey") or os.environ.get("OPENAI_API_KEY", "")
            if not key:
                raise RuntimeError("OpenAI API key not configured")
            text, mdl = _ask_openai(prompt, "https://api.openai.com/v1", c.get("openaiModel", "gpt-4o-mini"), key, timeout)
        elif prov == "opencode":
            text, mdl = _ask_opencode(prompt, c, timeout)
        else:
            raise RuntimeError(f"Provider '{prov}' is not an external LLM")
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _add_log({"provider": prov, "model": mdl, "ms": ms, "est_tokens": max(1, len(prompt) // 4), "ok": True})
        return {"text": text, "provider": prov, "model": mdl, "ms": ms}
    except Exception as e:
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _add_log({"provider": prov, "model": "", "ms": ms, "est_tokens": max(1, len(prompt) // 4), "ok": False, "error": str(e)[:180]})
        raise
