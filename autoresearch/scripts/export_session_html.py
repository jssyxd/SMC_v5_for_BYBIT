#!/usr/bin/env python3
"""Export the current omp session (user prompts + assistant replies) to a redacted HTML file."""
from __future__ import annotations

import argparse
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
DEFAULT_SESSION_DIR = Path.home() / ".omp" / "agent" / "sessions" / "--W--SMC-bybit-Grok--"


def collect_secrets() -> list[str]:
    secrets: set[str] = set()
    for name in ("env.md", "bybit_deployment_env.md"):
        p = WORKSPACE / name
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            if any(k in line.lower() for k in ("api key", "api secret", "password", "apikey", "secret")):
                for part in re.split(r"[:：]", line, maxsplit=1)[1:]:
                    val = part.strip().strip("\"'`")
                    if len(val) >= 6:
                        secrets.add(val)
            for pat in (r"sk-[A-Za-z0-9_-]{16,}", r"KGAT_[A-Za-z0-9]+", r"hf_[A-Za-z0-9]+", r"ghp_[A-Za-z0-9]+"):
                secrets.update(re.findall(pat, line))
    return sorted(secrets, key=len, reverse=True)


SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"KGAT_[A-Za-z0-9]{16,}"),
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
]


def redact(text: str, secrets: list[str]) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "[REDACTED]")
    for pat in SECRET_PATTERNS:
        text = pat.sub("[REDACTED]", text)
    return text


def md_to_html(text: str) -> str:
    """Small, dependency-free markdown subset; keeps pre-wrap readability."""
    escaped = html.escape(text)
    # fenced code blocks
    def fence(m: re.Match) -> str:
        lang = html.escape(m.group(1) or "")
        body = m.group(2)
        return f"<pre class='code'><code data-lang='{lang}'>{body}</code></pre>"
    escaped = re.sub(r"```([^\n`]*)\n(.*?)```", fence, escaped, flags=re.S)
    lines = []
    for line in escaped.splitlines():
        if line.startswith("<pre class='code'>"):
            lines.append(line)
            continue
        if re.match(r"^#{1,4}\s+", line):
            level = len(line) - len(line.lstrip("#"))
            lines.append(f"<h{min(level + 2, 6)}>{line.lstrip('# ').strip()}</h{min(level + 2, 6)}>")
        elif re.match(r"^[-*]\s+", line):
            lines.append(f"<div class='li'>• {line[2:]}</div>")
        elif line.startswith("&gt;"):
            lines.append(f"<blockquote>{line[4:].strip()}</blockquote>")
        elif line.strip() == "":
            lines.append("<div class='gap'></div>")
        else:
            lines.append(f"<div>{line}</div>")
    out = "\n".join(lines)
    out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", out)
    return out


def load_messages(session_path: Path) -> list[dict]:
    rows = []
    for line in session_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("type") != "message":
            continue
        m = r.get("message") or {}
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        content = m.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": str(content)}]
        texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        text = "\n".join(t for t in texts if t and t.strip()).strip()
        if not text:
            continue
        rows.append({
            "role": role,
            "text": text,
            "ts": r.get("timestamp") or m.get("timestamp") or "",
        })
    return rows


def render(messages: list[dict], secrets: list[str], title: str) -> str:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    cards = []
    for i, m in enumerate(messages, 1):
        text = redact(m["text"], secrets)
        body = md_to_html(text)
        role = m["role"]
        label = "USER" if role == "user" else "AI AGENT"
        ts = m["ts"].replace("T", " ").replace("Z", " UTC") if m["ts"] else ""
        cards.append(
            f"<article class='msg {role}' id='m{i}' data-role='{role}'>"
            f"<div class='meta'><span class='role'>{label}</span><span class='idx'>#{i}</span><span class='ts'>{html.escape(ts)}</span></div>"
            f"<div class='body'>{body}</div></article>"
        )
    n_user = sum(1 for m in messages if m["role"] == "user")
    n_ai = len(messages) - n_user
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ --bg:#080b12; --panel:#101725; --panel2:#0c121d; --line:#1d2a3d; --fg:#e6edf7; --muted:#7f8ea5; --accent:#2dd4bf; --user:#60a5fa; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:14px/1.65 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,"Noto Sans SC",Arial,sans-serif; }}
header {{ position:sticky; top:0; z-index:10; background:rgba(8,11,18,.94); border-bottom:1px solid var(--line); padding:12px 20px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; }}
header h1 {{ margin:0; font-size:17px; color:var(--accent); }}
header .stats {{ color:var(--muted); font-size:12px; }}
header .grow {{ flex:1; }}
input[type=search] {{ background:var(--panel); color:var(--fg); border:1px solid var(--line); border-radius:8px; padding:6px 10px; font-size:12px; width:260px; }}
main {{ max-width:1180px; margin:0 auto; padding:18px 16px 80px; }}
.msg {{ border:1px solid var(--line); border-radius:12px; margin:12px 0; overflow:hidden; background:var(--panel2); }}
.msg.user {{ border-left:3px solid var(--user); }}
.msg.assistant {{ border-left:3px solid var(--accent); }}
.meta {{ display:flex; gap:10px; align-items:center; padding:7px 12px; background:rgba(255,255,255,.02); border-bottom:1px solid rgba(29,42,61,.7); font-size:11px; color:var(--muted); }}
.msg.user .role {{ color:var(--user); font-weight:700; letter-spacing:.4px; }}
.msg.assistant .role {{ color:var(--accent); font-weight:700; letter-spacing:.4px; }}
.body {{ padding:10px 14px; font-size:13.5px; overflow-wrap:anywhere; }}
.body h3,.body h4,.body h5 {{ margin:8px 0 4px; color:#c7d2e3; }}
.body .gap {{ height:6px; }}
.body .li {{ padding-left:10px; }}
.body blockquote {{ margin:5px 0; padding:4px 10px; border-left:3px solid var(--line); color:var(--muted); }}
code {{ background:rgba(45,212,191,.08); color:#99f6e4; padding:1px 4px; border-radius:4px; font-size:12px; }}
pre.code {{ background:#060910; border:1px solid var(--line); border-radius:8px; padding:10px 12px; overflow-x:auto; white-space:pre-wrap; font-size:12px; }}
pre.code code {{ background:transparent; color:#d1fae5; padding:0; }}
mark {{ background:rgba(245,158,11,.35); color:inherit; }}
.hidden {{ display:none; }}
.note {{ color:var(--muted); font-size:12px; margin:6px 0 16px; }}
</style>
</head>
<body>
<header>
  <h1>📈 SMC_v5_for_BYBIT · 对话完整记录</h1>
  <span class="stats">{len(messages)} 条消息 · User {n_user} · AI {n_ai} · 导出 {generated}</span>
  <span class="grow"></span>
  <input id="q" type="search" placeholder="搜索用户提示或 AI 回答…" aria-label="搜索对话">
</header>
<main>
  <div class="note">本文件由 oh-my-pi 会话 JSONL 导出；仅保留用户提示词与 AI Agent 回答文本，已对凭据/密钥做脱敏处理。原文中的工具调用与中间思考未导出。</div>
  {''.join(cards)}
</main>
<script>
(function () {{
  const q = document.getElementById('q');
  const cards = Array.from(document.querySelectorAll('.msg'));
  q.addEventListener('input', () => {{
    const needle = q.value.trim().toLowerCase();
    for (const c of cards) {{
      c.classList.toggle('hidden', needle && !c.textContent.toLowerCase().includes(needle));
    }}
  }});
}})();
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=WORKSPACE / "session_2026-12-22.html")
    ap.add_argument("--title", default="SMC_v5_for_BYBIT · 会话记录")
    ap.add_argument("--final-file", type=Path, default=None)
    args = ap.parse_args()
    if args.session is None:
        files = sorted(DEFAULT_SESSION_DIR.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            raise SystemExit(f"no session jsonl under {DEFAULT_SESSION_DIR}")
        args.session = files[0]
    messages = load_messages(args.session)
    if args.final_file and args.final_file.exists():
        messages.append({
            "role": "assistant",
            "text": args.final_file.read_text(encoding="utf-8"),
            "ts": datetime.now(timezone.utc).isoformat(),
        })
    secrets = collect_secrets()
    out = render(messages, secrets, args.title)
    out = redact(out, secrets)
    args.out.write_text(out, encoding="utf-8")
    print(f"wrote {args.out} ({len(out)} bytes), messages={len(messages)}, source={args.session}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
