# OMP session logs (agent conversations)

完整开发/审计会话的转写（HTML，自包含、可离线打开；自渲染、脱敏处理，长工具输出折叠）。

| 日期 (UTC) | Session | 内容 | HTML |
|---|---|---|---|
| 2026-12-14 | `01a2703a` | v5 实盘参数复盘、TP1 30% / TP2 70% 变体回测、逐笔对账、上传本会话 | [`2026-12-14_omp_session_01a2703a.html`](2026-12-14_omp_session_01a2703a.html) (md: [`2026-12-14_omp_session_01a2703a.md`](2026-12-14_omp_session_01a2703a.md)) |
| 2026-12-21 | `01a265db` | 仓库复审（v5 热更新）、实盘记录核对、训练流程分析、每 3/9 天重训评估、TP2 taker 模拟、15m 双文件同步 | [`2026-12-21_omp_session_01a265db.html`](2026-12-21_omp_session_01a265db.html) |

## 专题对话摘录

| 日期 (UTC) | 主题 | 记录 |
|---|---|---|
| 2026-12-21 | Bybit/OKX 4 笔连续 SL 判分差异分析（含 OKX 实盘日志与 Bybit 公共 K 线重建对照） | [`2026-12-21_bybit_okx_4sl_dialogue.md`](2026-12-21_bybit_okx_4sl_dialogue.md) |

> 生成：`python3 scripts/session_jsonl_to_html.py <session.jsonl> <out.html>`
> （source: `~/.omp/agent/sessions/-桌面/<ts>_<session-id>.jsonl`）。
