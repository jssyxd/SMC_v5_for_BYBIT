#!/usr/bin/env python3
"""Export every omp session that worked on this project into one HTML file.

Looks under ~/.omp/agent/sessions for session JSONL files whose cwd contains
SMC_Bybit or SMC_v5_for_BYBIT, including worker/worktree sessions.

Secrets are redacted before writing. Pass --secret-file for local files whose
values must be redacted literally (the files themselves are never copied).
"""
from __future__ import annotations

import argparse
import glob
import html
import json
import os
import re
from pathlib import Path

SESSIONS = Path(os.path.expanduser("~/.omp/agent/sessions"))
CAP = 20_000

REDACTIONS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "[REDACTED:github-token]"),
    (re.compile(r"sk-[A-Za-z0-9_-]{20,}"), "[REDACTED:api-key]"),
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "[REDACTED:hf-token]"),
    (re.compile(r"KGAT_[A-Za-z0-9]{20,}"), "[REDACTED:kaggle-token]"),
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I),
     "[REDACTED:uuid]"),
    (re.compile(r"(?i)(API Key|API Secret|password|passwd|密码|secretkey|secret_key|apikey|api_key|token)"
                r"(\s*[=:：]\s*[\"']?)([^\s\"',;<>]{6,})"), r"\1\2[REDACTED:secret]"),
]
SECRET_RE = re.compile(r"(?i)(API Key|API Secret|password|passwd|密码|secretkey|secret_key|apikey|api_key|token)")


def load_literals(paths: list[str]) -> list[str]:
    values: list[str] = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        # every non-empty value after a colon-like separator, plus obvious token forms
        for line in text.splitlines():
            line = line.strip().strip('"').strip("'")
            if not line:
                continue
            for sep in ("：", ":", "="):
                if sep in line:
                    val = line.split(sep, 1)[1].strip().strip('"').strip("'")
                    if len(val) >= 6 and not val.startswith("http") and " " not in val:
                        values.append(val)
            if len(line) >= 16 and re.fullmatch(r"[A-Za-z0-9_.\-]+", line):
                values.append(line)
        for m in re.finditer(r"gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{20,}", text):
            values.append(m.group(0))
    # longest first so a substring cannot partially survive; also redact long prefixes
    vals = {v for v in values if len(v) >= 6}
    for v in list(vals):
        if len(v) >= 12:
            vals.add(v[:8])
    return sorted(vals, key=len, reverse=True)


LITERALS: list[str] = []


def redact(text: str) -> str:
    for secret in LITERALS:
        text = text.replace(secret, "[REDACTED:secret]")
    for pattern, repl in REDACTIONS:
        text = pattern.sub(repl, text)
    return text


def cap(text: str, limit: int | None = CAP) -> str:
    if limit is None or len(text) <= limit:
        return text
    return text[:limit] + f"\n\n[truncated, {len(text) - limit} more characters]"


CSS = """
:root { --fg:#1c1c1c; --muted:#6b6b6b; --bg:#ffffff; --surface:#f6f6f6;
        --border:#e0e0e0; --user:#0b5fff; --asst:#0a7f5f; --tool:#8a5a00;
        --err:#b3261e; --think:#6b4fa8; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#e8e8e8; --muted:#9a9a9a; --bg:#161616; --surface:#1f1f1f;
          --border:#333; --user:#7aa7ff; --asst:#5fd0a8; --tool:#e0b060;
          --err:#ff8a80; --think:#b79cf0; }
}
* { box-sizing: border-box; }
body { margin:0; padding:24px; background:var(--bg); color:var(--fg);
       font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
h1 { font-size:22px; margin:0 0 4px; }
h2 { font-size:17px; margin:32px 0 8px; border-top:1px solid var(--border); padding-top:16px; }
.meta { color:var(--muted); font-size:12px; margin-bottom:8px; }
.toc a { color:var(--user); text-decoration:none; } .toc li { margin:2px 0; }
.msg { border-left:3px solid var(--border); padding:6px 12px; margin:10px 0;
       background:var(--surface); border-radius:0 4px 4px 0; }
.role { font-weight:600; font-size:12px; text-transform:uppercase; letter-spacing:.04em; }
.role.user { color:var(--user); } .role.assistant { color:var(--asst); }
.role.toolResult { color:var(--tool); } .role.developer { color:var(--muted); }
.role.thinking { color:var(--think); } .role.toolCall { color:var(--tool); }
.role.system { color:var(--muted); }
.ts { color:var(--muted); font-size:11px; font-weight:400; margin-left:8px; }
pre { margin:6px 0; padding:10px; background:var(--bg); border:1px solid var(--border);
      border-radius:4px; overflow-x:auto; white-space:pre-wrap; word-break:break-word;
      font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }
details { margin:6px 0; } summary { cursor:pointer; color:var(--muted); font-size:12px; }
.trunc { color:var(--err); font-size:11px; } .err { color:var(--err); }
"""


def block_html(block, full_text: bool = False) -> str:
    if isinstance(block, str):
        return f"<pre>{html.escape(cap(redact(block), None if full_text else CAP))}</pre>"
    if not isinstance(block, dict):
        return f"<pre>{html.escape(cap(redact(json.dumps(block, ensure_ascii=False))))}</pre>"
    kind = block.get("type", "?")
    if kind == "text":
        return f"<pre>{html.escape(cap(redact(block.get('text', '')), None if full_text else CAP))}</pre>"
    if kind == "thinking":
        body = cap(redact(block.get("thinking", "")))
        return f"<details><summary>thinking ({len(body)} chars)</summary><pre>{html.escape(body)}</pre></details>"
    if kind == "toolCall":
        name = block.get("name", block.get("toolName", "?"))
        args = block.get("input", block.get("args", block.get("arguments", {})))
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False, indent=2)
        body = cap(redact(str(args)))
        return f"<details><summary>tool {html.escape(str(name))}</summary><pre>{html.escape(body)}</pre></details>"
    body = cap(redact(json.dumps(block, ensure_ascii=False, indent=2)))
    return f"<details><summary>{html.escape(kind)}</summary><pre>{html.escape(body)}</pre></details>"


def session_meta(path: Path) -> tuple[str, str, str] | None:
    try:
        with path.open() as fh:
            for i, line in enumerate(fh):
                if i > 20:
                    break
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("type") == "session":
                    cwd = rec.get("cwd", "")
                    if "SMC_Bybit" not in cwd and "SMC_v5_for_BYBIT" not in cwd:
                        return None
                    return rec.get("title", ""), cwd, rec.get("timestamp", "")
    except Exception:
        return None
    return None


def render_session(path: Path, cwd: str, started: str) -> tuple[str, dict]:
    title = path.stem
    records = messages = 0
    parts: list[str] = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            records += 1
            kind = rec.get("type")
            if kind == "session":
                title = rec.get("title") or title
                started = rec.get("timestamp", started)
            elif kind == "title":
                title = rec.get("title") or title
            elif kind == "message":
                messages += 1
                msg = rec["message"]
                role = msg.get("role", "?")
                stamp = msg.get("timestamp", "")
                full = role in ("user", "assistant")
                body = "".join(block_html(b, full_text=full) for b in (msg.get("content") or []))
                if not body:
                    continue
                if role == "toolResult":
                    label = f"结果 {msg.get('toolName', '')}"
                    if msg.get("isError"):
                        label += " 出错"
                    parts.append(f'<div class="msg"><details><summary class="role toolResult">{html.escape(label)}</summary>{body}</details></div>')
                    continue
                parts.append(f'<div class="msg"><div class="role {html.escape(role)}">{html.escape(role)}<span class="ts">{html.escape(str(stamp))}</span></div>{body}</div>')
            elif kind == "custom_message":
                parts.append(f'<div class="msg"><div class="role system">{html.escape(str(rec.get("customType", "note")))}</div>{block_html(rec.get("content", ""))}</div>')
    sid = path.stem.split("_")[-1][:8]
    header = (f'<h2 id="{html.escape(path.stem)}">{html.escape(title)}</h2>'
              f'<div class="meta">{html.escape(sid)} · workspace {html.escape(cwd)} · started {html.escape(started)} · '
              f'{records} records · {messages} messages · {path.stat().st_size / 1e6:.2f} MB source</div>')
    return header + "".join(parts), {"stem": path.stem, "title": title, "cwd": cwd, "records": records, "messages": messages, "size": path.stat().st_size, "started": started}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--secret-file", action="append", default=[])
    args = ap.parse_args()
    global LITERALS
    LITERALS = load_literals(args.secret_file)
    files: list[tuple[str, str, Path]] = []
    for raw in glob.glob(str(SESSIONS / "*" / "*.jsonl")):
        p = Path(raw)
        meta = session_meta(p)
        if meta is None:
            continue
        title, cwd, started = meta
        files.append((started or "", title, p))
    files.sort(key=lambda x: x[0])
    bodies, index = [], []
    for started, title, path in files:
        meta = session_meta(path)
        if meta is None:
            continue
        body, m = render_session(path, meta[1], meta[2])
        bodies.append(body)
        index.append(m)
    toc = "".join(
        f'<li><a href="#{html.escape(m["stem"])}">{html.escape(m["title"])}</a> '
        f'<span class="ts">{html.escape(m["started"])} · {m["messages"]} messages</span></li>'
        for m in index
    )
    page = ("<!doctype html><html lang=\"zh\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            "<title>SMC Bybit 全量对话记录</title>"
            f"<style>{CSS}</style></head><body><h1>SMC Bybit 全量对话记录</h1>"
            '<div class="meta">所有 cwd 位于 SMC_Bybit / SMC_v5_for_BYBIT 的 omp 会话（含子代理与工作树会话）。'
            '用户与助手正文按原文保留，工具输出与思考过程在可展开区块中；密钥、密码、令牌已脱敏。</div>'
            f'<ul class="toc">{toc}</ul>' + "".join(bodies) + "</body></html>")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(json.dumps({"out": str(out), "bytes": out.stat().st_size, "sessions": len(index),
                      "messages": sum(m["messages"] for m in index),
                      "records": sum(m["records"] for m in index)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
