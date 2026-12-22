"""Causal yearly IS/OOS factor evaluation, selection, bootstrap and null tests."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from scipy.stats import rankdata

from smc import data, specs
from smc.purge import purge_mask

from .factors import (BAR_MS, DAY_MS, HORIZONS, PRIMARY_HORIZON, compute_factors)

SYMBOLS = list(specs.SYMBOLS)
TEST_YEARS = [2023, 2024, 2025, 2026]
WARMUP_BARS = 400
TOP_K = 5
BOOTSTRAP_DRAWS = 500
PERMUTATION_DRAWS = 200
SEED = 20261222
SLIPPAGE_ONE_WAY = 0.0001  # 1.0 bp per side (not in governed OHLCV; explicit assumption)
COST_ONE_WAY = specs.TAKER_FEE_RATE + SLIPPAGE_ONE_WAY  # 6.5 bps one-way taker
BLOCK_SAMPLES = 24  # 24 x 4-bar samples = one UTC day at 15m bars
MIN_IS_TRADES = 100
EPS = 1e-12


def utc_ms(year: int, month: int = 1, day: int = 1) -> int:
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp() * 1000)


def load_panel(symbols: list[str] | None = None) -> tuple[dict, list[dict]]:
    symbols = symbols or SYMBOLS
    panel: dict[str, dict] = {}
    catalog: list[dict] | None = None
    for sym in symbols:
        df = data.load_bars(sym, "15m", validate=True)
        mat, cat = compute_factors(df)
        if catalog is None:
            catalog = cat
        if list(mat.columns) != [c["factor"] for c in catalog]:
            raise ValueError("factor catalog/order mismatch")
        arr = mat.to_numpy(dtype=np.float32)
        panel[sym] = {
            "factors": arr,
            "finite": np.isfinite(arr).all(axis=1),
            "open": df["open"].to_numpy(dtype=np.float64),
            "close_ms": df["close_ms"].to_numpy(dtype=np.int64),
            "timestamp": df["timestamp"].to_numpy(dtype=np.int64),
            "n": len(df),
        }
    return panel, catalog or []


def fold_sample_indices(close_ms: np.ndarray, n: int, test_start_ms: int,
                        test_end_ms: int, horizon: int = PRIMARY_HORIZON,
                        max_horizon: int = max(HORIZONS)) -> dict:
    """Build purged IS and untouched OOS decision indices for one annual fold."""
    # Require an H-bar embargo between the last admitted IS label and OOS start.
    train_end_ms = test_start_ms - horizon * BAR_MS
    pm = purge_mask(close_ms, train_end_ms, test_start_ms, horizon, bar_ms=BAR_MS)
    mask = np.asarray(pm["mask"], dtype=bool)
    j_all = np.arange(len(mask), dtype=np.int64)
    # open-to-open label uses open[j+h+1], so leave max_horizon+1 bars of room.
    room = j_all <= (n - max_horizon - 2)
    is_idx = j_all[mask & room]
    j_is = is_idx[::horizon]
    oos_mask = ((close_ms[j_all] >= test_start_ms)
                & (close_ms[j_all + horizon] <= test_end_ms)
                & room)
    oos_idx = j_all[oos_mask]
    j_oos = oos_idx[::horizon]
    return {
        "j_is": j_is,
        "j_oos": j_oos,
        "train_end_ms": int(train_end_ms),
        "purge_bars": int(pm["purge_bars"]),
        "purge_ok": bool(pm["ok"]),
        "purge_violations": list(pm["violations"]),
        "is_last_decision_ms": int(close_ms[j_is[-1]]) if len(j_is) else None,
        "is_last_outcome_ms": int(close_ms[j_is[-1] + horizon]) if len(j_is) else None,
        "oos_first_decision_ms": int(close_ms[j_oos[0]]) if len(j_oos) else None,
        "oos_last_outcome_ms": int(close_ms[j_oos[-1] + horizon]) if len(j_oos) else None,
    }


def _label(open_arr: np.ndarray, j: np.ndarray, h: int) -> np.ndarray:
    return np.log(open_arr[j + h + 1] / open_arr[j + 1])


def _spearman_from_ranks(rx: np.ndarray, ry: np.ndarray) -> np.ndarray:
    rxc = rx - rx.mean(axis=0, keepdims=True)
    ryc = ry - ry.mean()
    denom = np.sqrt((rxc * rxc).sum(axis=0) * float((ryc * ryc).sum())) + EPS
    return (rxc.T @ ryc) / denom


def _positions(X: np.ndarray, medians: np.ndarray, orient: np.ndarray) -> np.ndarray:
    pos = np.sign(X - medians[None, :]) * orient[None, :]
    return np.nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0)


def evaluate_positions(pos: np.ndarray, y: np.ndarray, cost_one_way: float,
                       inv: np.ndarray | None = None, nb: int | None = None) -> tuple[dict, dict | None]:
    m = len(y)
    prev = np.zeros_like(pos)
    if m > 1:
        prev[1:] = pos[:-1]
    turn = np.abs(pos - prev)
    active = pos != 0
    gross = pos * y[:, None]
    cost_vec = turn * cost_one_way
    net = gross - cost_vec
    stats = {
        "n": m,
        "trades": active.sum(axis=0).astype(np.float64),
        "gross_sum": gross.sum(axis=0).astype(np.float64),
        "cost_sum": cost_vec.sum(axis=0).astype(np.float64),
        "net_sum": net.sum(axis=0).astype(np.float64),
        "gross_wins": (active & (gross > 0)).sum(axis=0).astype(np.float64),
        "net_wins": (active & (net > 0)).sum(axis=0).astype(np.float64),
        "turnover_sum": turn.sum(axis=0).astype(np.float64),
    }
    blocks = None
    if inv is not None and nb is not None:
        F = pos.shape[1]
        block_trades = np.zeros((nb, F), dtype=np.float64)
        block_net_sum = np.zeros((nb, F), dtype=np.float64)
        block_gross_sum = np.zeros((nb, F), dtype=np.float64)
        block_cost_sum = np.zeros((nb, F), dtype=np.float64)
        block_gross_wins = np.zeros((nb, F), dtype=np.float64)
        block_net_wins = np.zeros((nb, F), dtype=np.float64)
        for f in range(F):
            block_trades[:, f] = np.bincount(inv, weights=active[:, f], minlength=nb)
            block_net_sum[:, f] = np.bincount(inv, weights=net[:, f], minlength=nb)
            block_gross_sum[:, f] = np.bincount(inv, weights=gross[:, f], minlength=nb)
            block_cost_sum[:, f] = np.bincount(inv, weights=cost_vec[:, f], minlength=nb)
            block_gross_wins[:, f] = np.bincount(
                inv, weights=(active[:, f] & (gross[:, f] > 0)).astype(float), minlength=nb)
            block_net_wins[:, f] = np.bincount(
                inv, weights=(active[:, f] & (net[:, f] > 0)).astype(float), minlength=nb)
        blocks = {
            "block_n": np.bincount(inv, minlength=nb).astype(np.float64),
            "block_trades": block_trades,
            "block_net_sum": block_net_sum,
            "block_gross_sum": block_gross_sum,
            "block_cost_sum": block_cost_sum,
            "block_gross_wins": block_gross_wins,
            "block_net_wins": block_net_wins,
        }
    return stats, blocks


def _empty_acc(ncols: int) -> dict[str, np.ndarray]:
    return {
        "trades": np.zeros(ncols), "gross_sum": np.zeros(ncols),
        "cost_sum": np.zeros(ncols), "net_sum": np.zeros(ncols),
        "gross_wins": np.zeros(ncols), "net_wins": np.zeros(ncols),
        "turnover_sum": np.zeros(ncols),
    }


def _add_acc(acc: dict, stats: dict) -> None:
    for k in acc:
        acc[k] += stats[k]


def _metrics_from_acc(acc: dict, n_samples: int, names: list[str],
                      ic: dict[str, float] | None = None,
                      ic_symbols: dict[str, list[float]] | None = None,
                      decay: dict[str, dict[str, float]] | None = None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i, name in enumerate(names):
        trades = float(acc["trades"][i])
        d = {
            "n_samples": int(n_samples),
            "trades": int(round(trades)),
            "active_frac": float(trades / n_samples) if n_samples else 0.0,
            "gross_ev_bps": float(acc["gross_sum"][i] / trades * 1e4) if trades > 0 else 0.0,
            "cost_bps": float(acc["cost_sum"][i] / trades * 1e4) if trades > 0 else 0.0,
            "net_ev_bps": float(acc["net_sum"][i] / trades * 1e4) if trades > 0 else 0.0,
            "net_ev_per_period_bps": float(acc["net_sum"][i] / n_samples * 1e4) if n_samples else 0.0,
            "hit_rate": float(acc["gross_wins"][i] / trades) if trades > 0 else 0.0,
            "net_win_rate": float(acc["net_wins"][i] / trades) if trades > 0 else 0.0,
            "turnover_per_trade": float(acc["turnover_sum"][i] / trades) if trades > 0 else 0.0,
        }
        if ic is not None:
            d["ic_spearman"] = float(ic.get(name, 0.0))
        if ic_symbols is not None:
            d["ic_symbols"] = [float(v) for v in ic_symbols.get(name, [])]
        if decay is not None:
            d["ic_decay"] = {str(h): float(v) for h, v in decay.get(name, {}).items()}
        out[name] = d
    return out


def _select_from_is(is_metrics: dict[str, dict], names: list[str]) -> tuple[list[str], list[str], list[str]]:
    eligible = [
        name for name in names
        if is_metrics[name]["trades"] >= MIN_IS_TRADES
        and is_metrics[name]["net_ev_bps"] > 0.0
        and np.isfinite(is_metrics[name]["net_ev_bps"])
    ]
    eligible.sort(key=lambda n: (-abs(is_metrics[n]["ic_spearman"]),
                                 -is_metrics[n]["net_ev_bps"], n))
    by_net = sorted(names, key=lambda n: (-is_metrics[n]["net_ev_bps"],
                                          -abs(is_metrics[n]["ic_spearman"]), n))
    return eligible[:TOP_K], eligible, by_net[:TOP_K]


def bootstrap_from_block_parts(parts: list[dict[str, np.ndarray]],
                               fold_ranges: list[tuple[int, int]],
                               names: list[str], draws: int, seed: int) -> dict[str, dict]:
    keys = ("block_trades", "block_net_sum", "block_gross_sum", "block_cost_sum",
            "block_gross_wins", "block_net_wins")
    arrays = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
    block_n = np.concatenate([p["block_n"] for p in parts], axis=0)[:, None]
    n_blocks = arrays["block_trades"].shape[0]
    n_cols = arrays["block_trades"].shape[1]
    rng = np.random.default_rng(seed)
    W = np.zeros((draws, n_blocks), dtype=np.float32)
    for lo, hi in fold_ranges:
        k = hi - lo
        if k <= 0:
            continue
        for b in range(draws):
            idx = rng.integers(0, k, size=k) + lo
            W[b] += np.bincount(idx, minlength=n_blocks).astype(np.float32)
    draw_trades = W @ arrays["block_trades"].astype(np.float32)
    draw_net = W @ arrays["block_net_sum"].astype(np.float32)
    draw_gross = W @ arrays["block_gross_sum"].astype(np.float32)
    draw_cost = W @ arrays["block_cost_sum"].astype(np.float32)
    draw_gwin = W @ arrays["block_gross_wins"].astype(np.float32)
    draw_nwin = W @ arrays["block_net_wins"].astype(np.float32)
    draw_n = (W @ block_n.astype(np.float32))[:, 0]
    safe = np.maximum(draw_trades, 1.0)
    net_ev = np.where(draw_trades > 0, draw_net / safe * 1e4, np.nan)
    gross_ev = np.where(draw_trades > 0, draw_gross / safe * 1e4, np.nan)
    cost_bps = np.where(draw_trades > 0, draw_cost / safe * 1e4, np.nan)
    hit = np.where(draw_trades > 0, draw_gwin / safe, np.nan)
    net_ev_p = np.where(draw_n[:, None] > 0, draw_net / np.maximum(draw_n[:, None], 1.0) * 1e4, np.nan)
    out: dict[str, dict] = {}
    for j, name in enumerate(names):
        vals = net_ev[:, j]
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            out[name] = {
                "net_ev_bps_ci95": [0.0, 0.0], "net_ev_bps_median": 0.0,
                "p_net_ev_positive": 0.0, "vacuity": 1.0,
                "gross_ev_bps_ci95": [0.0, 0.0], "cost_bps_ci95": [0.0, 0.0],
                "hit_rate_ci95": [0.0, 0.0], "net_ev_per_period_bps_ci95": [0.0, 0.0],
                "draws": 0,
            }
            continue
        out[name] = {
            "net_ev_bps_ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "net_ev_bps_median": float(np.percentile(vals, 50)),
            "p_net_ev_positive": float((vals > 0).mean()),
            "vacuity": float((vals <= 0).mean()),
            "gross_ev_bps_ci95": [float(np.nanpercentile(gross_ev[:, j], 2.5)),
                                  float(np.nanpercentile(gross_ev[:, j], 97.5))],
            "cost_bps_ci95": [float(np.nanpercentile(cost_bps[:, j], 2.5)),
                              float(np.nanpercentile(cost_bps[:, j], 97.5))],
            "hit_rate_ci95": [float(np.nanpercentile(hit[:, j], 2.5)),
                              float(np.nanpercentile(hit[:, j], 97.5))],
            "net_ev_per_period_bps_ci95": [float(np.nanpercentile(net_ev_p[:, j], 2.5)),
                                           float(np.nanpercentile(net_ev_p[:, j], 97.5))],
            "draws": int(len(vals)),
        }
    return out


def block_permutation_null(segments: list[dict], n_factors: int, draws: int,
                           seed: int) -> dict:
    rng = np.random.default_rng(seed)
    prepared: list[dict] = []
    for seg in segments:
        ry = seg["ry_c"]
        if len(ry) % BLOCK_SAMPLES == 0:
            blocks = ry.reshape(-1, BLOCK_SAMPLES)
            mode = "2d"
        else:
            blocks = [ry[i:i + BLOCK_SAMPLES] for i in range(0, len(ry), BLOCK_SAMPLES)]
            mode = "list"
        prepared.append({"rx_c": seg["rx_c"], "ry": ry, "denom": seg["denom"],
                         "blocks": blocks, "mode": mode})
    null = np.zeros((draws, n_factors), dtype=np.float64)
    obs = np.zeros(n_factors, dtype=np.float64)
    for seg in prepared:
        obs += (seg["rx_c"].T @ seg["ry"]) / seg["denom"]
    obs /= max(1, len(prepared))
    for b in range(draws):
        tot = np.zeros(n_factors, dtype=np.float64)
        for seg in prepared:
            if seg["mode"] == "2d":
                perm = rng.permutation(seg["blocks"].shape[0])
                ry_perm = seg["blocks"][perm].reshape(-1)
            else:
                bl = seg["blocks"]
                perm = rng.permutation(len(bl))
                ry_perm = np.concatenate([bl[i] for i in perm])
            tot += (seg["rx_c"].T @ ry_perm) / seg["denom"]
        null[b] = tot / max(1, len(prepared))
    abs_obs = np.abs(obs)
    abs_null = np.abs(null)
    p_values = (1.0 + (abs_null >= abs_obs[None, :]).sum(axis=0)) / (draws + 1.0)
    order = np.argsort(p_values)
    q_sorted = np.empty(n_factors)
    running = 1.0
    for rank, idx in enumerate(order[::-1], start=1):
        # rank from largest p downwards; convert to BH step-up
        pos = n_factors - rank + 1
        val = p_values[idx] * n_factors / pos
        running = min(running, val)
        q_sorted[idx] = running
    null_max = abs_null.max(axis=1)
    null_max95 = float(np.percentile(null_max, 95))
    return {
        "draws": int(draws),
        "seed": int(seed),
        "observed_pooled_spearman_ic": obs.tolist(),
        "p_value": p_values.tolist(),
        "bh_q_value": q_sorted.tolist(),
        "null_max_abs_ic_p95": null_max95,
        "null_max_abs_ic_median": float(np.percentile(null_max, 50)),
        "familywise_pass": (abs_obs > null_max95).tolist(),
    }


def build_all(symbols: list[str] | None = None, verbose: bool = False) -> dict:
    symbols = list(symbols or SYMBOLS)
    panel, catalog = load_panel(symbols)
    names = [c["factor"] for c in catalog]
    F = len(names)
    ext_names = names + ["ENSEMBLE_SELECTED"]

    # Fold-invariant metadata.
    first_close = min(int(v["close_ms"][0]) for v in panel.values())
    last_close = max(int(v["close_ms"][-1]) for v in panel.values())

    folds_out: list[dict] = []
    pooled_acc = _empty_acc(F + 1)
    pooled_n = 0
    pooled_ic_sum = np.zeros(F)
    pooled_ic_segments = 0
    pooled_decay_sum = {h: np.zeros(F) for h in HORIZONS}
    all_block_parts: list[dict[str, np.ndarray]] = []
    fold_block_ranges: list[tuple[int, int]] = []
    null_segments: list[dict] = []
    fold_net_ev: dict[str, list[float]] = {n: [] for n in names}
    fold_ic: dict[str, list[float]] = {n: [] for n in names}
    ensemble_fold_net: list[float] = []

    for fold_i, year in enumerate(TEST_YEARS, start=1):
        test_start = utc_ms(year)
        test_end = utc_ms(year + 1)

        segs: dict[str, dict] = {}
        ic_is_syms: list[np.ndarray] = []
        ic_oos_syms: list[np.ndarray] = []
        decay_syms: dict[int, list[np.ndarray]] = {h: [] for h in HORIZONS}
        medians_by_sym: dict[str, np.ndarray] = {}
        fold_meta: dict = {
            "fold": fold_i, "test_year": year,
            "test_start_ms": test_start, "test_end_ms": test_end,
            "horizon": PRIMARY_HORIZON,
        }

        # Pass 1: per-symbol sample construction, rankings, ICs, frozen medians.
        for sym in symbols:
            d = panel[sym]
            n = d["n"]
            fi = fold_sample_indices(d["close_ms"], n, test_start, test_end)
            j_is, j_oos = fi["j_is"], fi["j_oos"]
            if len(j_is) == 0 or len(j_oos) == 0:
                raise ValueError(f"empty samples for {sym} {year}")
            # Ensure warmup rows are finite; drop leading warmup rows from both grids.
            finite = d["finite"]
            j_is = j_is[finite[j_is]]
            j_oos = j_oos[finite[j_oos]]
            X_is = d["factors"][j_is].astype(np.float64)
            X_oos = d["factors"][j_oos].astype(np.float64)
            y_is = _label(d["open"], j_is, PRIMARY_HORIZON)
            y_oos = _label(d["open"], j_oos, PRIMARY_HORIZON)
            medians = np.median(X_is, axis=0)
            medians_by_sym[sym] = medians

            rx_is = rankdata(X_is, axis=0)
            ry_is = rankdata(y_is)
            ic_is = _spearman_from_ranks(rx_is, ry_is)
            rx_oos = rankdata(X_oos, axis=0)
            ry_oos = rankdata(y_oos)
            ic_oos = _spearman_from_ranks(rx_oos, ry_oos)
            ic_is_syms.append(ic_is)
            ic_oos_syms.append(ic_oos)

            decay_one: dict[int, np.ndarray] = {}
            for h in HORIZONS:
                y_h = y_oos if h == PRIMARY_HORIZON else _label(d["open"], j_oos, h)
                ry_h = rankdata(y_h)
                ic_h = _spearman_from_ranks(rx_oos, ry_h)
                decay_syms[h].append(ic_h)
                decay_one[h] = ic_h
            # Rank-centered segment for permutation null.
            rxc = (rx_oos - rx_oos.mean(axis=0, keepdims=True)).astype(np.float32)
            ryc = (ry_oos - ry_oos.mean()).astype(np.float32)
            denom = np.sqrt((rxc * rxc).sum(axis=0) * float((ryc * ryc).sum())) + EPS
            null_segments.append({"rx_c": rxc, "ry_c": ryc, "denom": denom, "m": len(j_oos)})

            inv_is, nb_is = _day_blocks(d["close_ms"][j_is])
            inv_oos, nb_oos = _day_blocks(d["close_ms"][j_oos])
            segs[sym] = {
                "X_is": X_is, "X_oos": X_oos, "y_is": y_is, "y_oos": y_oos,
                "j_is": j_is, "j_oos": j_oos, "medians": medians,
                "inv_is": inv_is, "nb_is": nb_is,
                "inv_oos": inv_oos, "nb_oos": nb_oos,
                "decay": decay_one, "fi": fi,
            }
            fold_meta.setdefault("symbols", {})[sym] = {
                "n_is": int(len(j_is)), "n_oos": int(len(j_oos)),
                "is_last_decision_ms": int(d["close_ms"][j_is[-1]]),
                "is_last_outcome_ms": int(d["close_ms"][j_is[-1] + PRIMARY_HORIZON]),
                "oos_first_decision_ms": int(d["close_ms"][j_oos[0]]),
                "oos_last_outcome_ms": int(d["close_ms"][j_oos[-1] + PRIMARY_HORIZON]),
                "purge_ok": fi["purge_ok"],
                "purge_bars": fi["purge_bars"],
                "purge_violations": fi["purge_violations"],
            }

        mean_is_ic = np.mean(ic_is_syms, axis=0)
        mean_oos_ic = np.mean(ic_oos_syms, axis=0)
        orient = np.where(mean_is_ic > 0, 1.0, np.where(mean_is_ic < 0, -1.0, 0.0))
        decay_mean = {h: np.mean(decay_syms[h], axis=0) for h in HORIZONS}
        ic_is_map = {name: float(mean_is_ic[i]) for i, name in enumerate(names)}
        ic_oos_map = {name: float(mean_oos_ic[i]) for i, name in enumerate(names)}
        ic_is_syms_map = {name: [float(v[i]) for v in ic_is_syms] for i, name in enumerate(names)}
        ic_oos_syms_map = {name: [float(v[i]) for v in ic_oos_syms] for i, name in enumerate(names)}
        decay_map = {name: {str(h): float(decay_mean[h][i]) for h in HORIZONS}
                     for i, name in enumerate(names)}

        # Pass 2: positions, stats, block sums.
        is_acc = _empty_acc(F)
        oos_acc = _empty_acc(F)
        fold_block_parts: list[dict[str, np.ndarray]] = []
        per_sym_pos: dict[str, dict] = {}
        for sym in symbols:
            s = segs[sym]
            pos_is = _positions(s["X_is"], s["medians"], orient)
            pos_oos = _positions(s["X_oos"], s["medians"], orient)
            st_is, _ = evaluate_positions(pos_is, s["y_is"], COST_ONE_WAY)
            st_oos, bl_oos = evaluate_positions(
                pos_oos, s["y_oos"], COST_ONE_WAY, s["inv_oos"], s["nb_oos"])
            _add_acc(is_acc, st_is)
            _add_acc(oos_acc, st_oos)
            per_sym_pos[sym] = {
                "pos_is": pos_is, "pos_oos": pos_oos,
                "y_is": s["y_is"], "y_oos": s["y_oos"],
                "inv_is": s["inv_is"], "nb_is": s["nb_is"],
                "inv_oos": s["inv_oos"], "nb_oos": s["nb_oos"],
                "blocks_oos": bl_oos,
            }
        n_is = sum(len(segs[s]["j_is"]) for s in symbols)
        n_oos = sum(len(segs[s]["j_oos"]) for s in symbols)
        is_metrics = _metrics_from_acc(is_acc, n_is, names, ic_is_map, ic_is_syms_map)
        oos_metrics = _metrics_from_acc(oos_acc, n_oos, names, ic_oos_map, ic_oos_syms_map, decay_map)

        selected, eligible, top_is_by_net = _select_from_is(is_metrics, names)
        sel_idx = [names.index(nm) for nm in selected]

        # Ensemble of selected factors (equal weight), evaluated with frozen IS params.
        ens_is_acc = _empty_acc(1)
        ens_oos_acc = _empty_acc(1)
        fold_block_parts_final: list[dict[str, np.ndarray]] = []
        for sym in symbols:
            sp = per_sym_pos[sym]
            if sel_idx:
                p_is = sp["pos_is"][:, sel_idx].mean(axis=1, keepdims=True)
                p_oos = sp["pos_oos"][:, sel_idx].mean(axis=1, keepdims=True)
            else:
                p_is = np.zeros((len(sp["y_is"]), 1))
                p_oos = np.zeros((len(sp["y_oos"]), 1))
            es_is, _ = evaluate_positions(p_is, sp["y_is"], COST_ONE_WAY)
            es_oos, eb_oos = evaluate_positions(
                p_oos, sp["y_oos"], COST_ONE_WAY, sp["inv_oos"], sp["nb_oos"])
            _add_acc(ens_is_acc, es_is)
            _add_acc(ens_oos_acc, es_oos)
            # Combine per-symbol factor blocks + ensemble column.
            fac_b = sp["blocks_oos"]
            comb = {
                "block_n": fac_b["block_n"],
                "block_trades": np.concatenate([fac_b["block_trades"], eb_oos["block_trades"]], axis=1),
                "block_net_sum": np.concatenate([fac_b["block_net_sum"], eb_oos["block_net_sum"]], axis=1),
                "block_gross_sum": np.concatenate([fac_b["block_gross_sum"], eb_oos["block_gross_sum"]], axis=1),
                "block_cost_sum": np.concatenate([fac_b["block_cost_sum"], eb_oos["block_cost_sum"]], axis=1),
                "block_gross_wins": np.concatenate([fac_b["block_gross_wins"], eb_oos["block_gross_wins"]], axis=1),
                "block_net_wins": np.concatenate([fac_b["block_net_wins"], eb_oos["block_net_wins"]], axis=1),
            }
            fold_block_parts_final.append(comb)
        # Append ensemble stats to fold accumulators for pooled metrics.
        ens_is_m = _metrics_from_acc(ens_is_acc, n_is, ["ENSEMBLE_SELECTED"])["ENSEMBLE_SELECTED"]
        ens_oos_m = _metrics_from_acc(ens_oos_acc, n_oos, ["ENSEMBLE_SELECTED"])["ENSEMBLE_SELECTED"]
        ensemble_fold_net.append(float(ens_oos_m["net_ev_bps"]))

        # Pooled OOS accumulators (factors + ensemble).
        for k in pooled_acc:
            pooled_acc[k][:F] += oos_acc[k]
            pooled_acc[k][F] += ens_oos_acc[k][0]
        pooled_n += n_oos
        pooled_ic_sum += mean_oos_ic * len(symbols)
        pooled_ic_segments += len(symbols)
        for h in HORIZONS:
            pooled_decay_sum[h] += decay_mean[h] * len(symbols)
        for i, nm in enumerate(names):
            fold_net_ev[nm].append(float(oos_metrics[nm]["net_ev_bps"]))
            fold_ic[nm].append(float(mean_oos_ic[i]))

        # Store block parts and fold block range.
        fold_parts = []
        fold_blocks_total = 0
        for comb in fold_block_parts_final:
            fold_parts.append(comb)
            fold_blocks_total += comb["block_n"].shape[0]
        start_block = sum(p["block_n"].shape[0] for p in all_block_parts)
        all_block_parts.extend(fold_parts)
        fold_block_ranges.append((start_block, start_block + fold_blocks_total))

        fold_rec = {
            **fold_meta,
            "n_is_samples": int(n_is),
            "n_oos_samples": int(n_oos),
            "purge_bar_ms": BAR_MS,
            "train_end_ms": int(min(segs[s]["fi"]["train_end_ms"] for s in symbols)),
            "purge_bars": int(segs[symbols[0]]["fi"]["purge_bars"]),
            "selection": {
                "objective": "IS cost-aware gate: trades>=100, net_ev_bps>0; rank by |IS Spearman IC|, net_ev_bps",
                "top_k": TOP_K, "min_is_trades": MIN_IS_TRADES,
                "eligible_count": len(eligible),
                "eligible": eligible,
                "selected": selected,
                "top_is_by_net_ev": top_is_by_net,
            },
            "frozen": {
                "orientations": {nm: float(orient[i]) for i, nm in enumerate(names)},
                "medians_by_symbol": {
                    sym: {nm: float(segs[sym]["medians"][i]) for i, nm in enumerate(names)}
                    for sym in symbols
                },
            },
            "factors": {nm: {"is": is_metrics[nm], "oos": oos_metrics[nm]} for nm in names},
            "ensemble": {
                "selected": selected,
                "is": ens_is_m, "oos": ens_oos_m,
            },
        }
        folds_out.append(fold_rec)
        if verbose:
            print(f"fold {year}: selected={selected} ensemble_oos_net_ev_bps={ens_oos_m['net_ev_bps']:.3f}")

    # Pooled OOS metrics.
    pooled_ic_map = {nm: float(pooled_ic_sum[i] / max(1, pooled_ic_segments))
                     for i, nm in enumerate(names)}
    pooled_decay_map = {nm: {str(h): float(pooled_decay_sum[h][i] / max(1, pooled_ic_segments))
                             for h in HORIZONS} for i, nm in enumerate(names)}
    pooled_oos = _metrics_from_acc(pooled_acc, pooled_n, ext_names,
                                   {**pooled_ic_map, "ENSEMBLE_SELECTED": 0.0},
                                   None, {**pooled_decay_map, "ENSEMBLE_SELECTED": {}})
    for i, nm in enumerate(names):
        pooled_oos[nm]["fold_net_ev_bps"] = fold_net_ev[nm]
        pooled_oos[nm]["fold_ic_spearman"] = fold_ic[nm]
        pooled_oos[nm]["positive_folds_net"] = int(sum(v > 0 for v in fold_net_ev[nm]))
        pooled_oos[nm]["positive_folds_ic"] = int(sum(v > 0 for v in fold_ic[nm]))
    pooled_oos["ENSEMBLE_SELECTED"]["fold_net_ev_bps"] = ensemble_fold_net
    pooled_oos["ENSEMBLE_SELECTED"]["positive_folds_net"] = int(sum(v > 0 for v in ensemble_fold_net))

    bootstrap = bootstrap_from_block_parts(
        all_block_parts, fold_block_ranges, ext_names, BOOTSTRAP_DRAWS, SEED)
    null = block_permutation_null(null_segments, F, PERMUTATION_DRAWS, SEED + 1)
    null_by_name = {
        nm: {
            "observed_pooled_spearman_ic": float(null["observed_pooled_spearman_ic"][i]),
            "p_value": float(null["p_value"][i]),
            "bh_q_value": float(null["bh_q_value"][i]),
            "familywise_pass": bool(null["familywise_pass"][i]),
        }
        for i, nm in enumerate(names)
    }
    null_summary = {
        "draws": null["draws"], "seed": null["seed"],
        "null_max_abs_ic_p95": null["null_max_abs_ic_p95"],
        "null_max_abs_ic_median": null["null_max_abs_ic_median"],
        "by_factor": null_by_name,
    }

    # Survivor gate (explicit, pre-registered in report).
    survivors: list[str] = []
    survivor_details: dict[str, dict] = {}
    for nm in names:
        fold_sel = sum(nm in f["selection"]["selected"] for f in folds_out)
        pm = pooled_oos[nm]
        bt = bootstrap[nm]
        nf = null_by_name[nm]
        checks = {
            "selected_in_at_least_2_folds": fold_sel >= 2,
            "pooled_oos_net_ev_bps_gt_0": pm["net_ev_bps"] > 0.0,
            "positive_oos_net_folds_ge_3_of_4": pm["positive_folds_net"] >= 3,
            "positive_oos_ic_folds_ge_3_of_4": pm["positive_folds_ic"] >= 3,
            "bootstrap_net_ev_ci95_lower_gt_0": bt["net_ev_bps_ci95"][0] > 0.0,
            "bootstrap_p_positive_ge_0.95": bt["p_net_ev_positive"] >= 0.95,
            "familywise_permutation_pass": nf["familywise_pass"],
        }
        survivor_details[nm] = {"selected_folds": fold_sel, "checks": checks,
                                "pass": all(checks.values())}
        if all(checks.values()):
            survivors.append(nm)

    uncertainty: dict[str, dict] = {}
    for nm in names:
        ic_values = [v for f in folds_out for v in f["factors"][nm]["oos"]["ic_symbols"]]
        ic_arr = np.asarray(ic_values, dtype=float)
        net_folds = np.asarray(fold_net_ev[nm], dtype=float)
        ic_folds = np.asarray(fold_ic[nm], dtype=float)
        p05 = float(np.percentile(ic_arr, 5)) if len(ic_arr) else 0.0
        p95 = float(np.percentile(ic_arr, 95)) if len(ic_arr) else 0.0
        uncertainty[nm] = {
            "fold_net_ev_bps": [float(v) for v in net_folds],
            "fold_ic_spearman": [float(v) for v in ic_folds],
            "positive_folds_net": int((net_folds > 0).sum()),
            "positive_folds_ic": int((ic_folds > 0).sum()),
            "fold_net_range_bps": float(net_folds.max() - net_folds.min()) if len(net_folds) else 0.0,
            "ic_symbol_fold_vacuity": float((ic_arr <= 0).mean()) if len(ic_arr) else 0.0,
            "ic_symbol_fold_p05": p05,
            "ic_symbol_fold_p95": p95,
            "ic_credal_width": p95 - p05,
        }
    uncertainty["ENSEMBLE_SELECTED"] = {
        "fold_net_ev_bps": [float(v) for v in ensemble_fold_net],
        "fold_ic_spearman": [],
        "positive_folds_net": int(sum(v > 0 for v in ensemble_fold_net)),
        "positive_folds_ic": 0,
        "fold_net_range_bps": float(max(ensemble_fold_net) - min(ensemble_fold_net)) if ensemble_fold_net else 0.0,
        "ic_symbol_fold_vacuity": float(bootstrap["ENSEMBLE_SELECTED"]["vacuity"]),
        "ic_symbol_fold_p05": 0.0,
        "ic_symbol_fold_p95": 0.0,
        "ic_credal_width": 0.0,
    }

    return {
        "meta": {
            "protocol": "expanding natural-year IS/OOS; non-overlapping 4-bar open-to-open horizon; purged boundary; cost-aware",
            "symbols": symbols,
            "data_start_close_ms": int(first_close),
            "data_end_close_ms": int(last_close),
            "test_years": TEST_YEARS,
            "horizon_bars": PRIMARY_HORIZON,
            "horizons_for_decay": list(HORIZONS),
            "bar_ms": BAR_MS,
            "cost_one_way_bps": COST_ONE_WAY * 1e4,
            "cost_assumption": {
                "taker_fee_bps": specs.TAKER_FEE_RATE * 1e4,
                "slippage_bps": SLIPPAGE_ONE_WAY * 1e4,
                "round_trip_if_flat_bps": COST_ONE_WAY * 2 * 1e4,
                "note": "Bybit taker fee from repo specs + 1bp/side explicit slippage assumption; no funding/L2 impact.",
            },
            "top_k": TOP_K,
            "min_is_trades": MIN_IS_TRADES,
            "warmup_bars": WARMUP_BARS,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": SEED,
            "permutation_draws": PERMUTATION_DRAWS,
            "permutation_seed": SEED + 1,
            "block_samples": BLOCK_SAMPLES,
            "label_definition": "log(open[j+H+1]/open[j+1]); decision at close_ms[j]; outcome known at close_ms[j+H]",
            "factor_count": F,
            "catalog_names": names,
            "survivors": survivors,
        },
        "catalog": catalog,
        "folds": folds_out,
        "pooled_oos": pooled_oos,
        "bootstrap": bootstrap,
        "null_permutation": null_summary,
        "survivor_criteria": {
            "selected_in_at_least_2_folds": True,
            "pooled_oos_net_ev_bps_gt_0": True,
            "positive_oos_net_folds_ge_3_of_4": True,
            "positive_oos_ic_folds_ge_3_of_4": True,
            "bootstrap_net_ev_ci95_lower_gt_0": True,
            "bootstrap_p_positive_ge_0.95": True,
            "familywise_permutation_pass": True,
        },
        "survivor_details": survivor_details,
        "survivors": survivors,
        "uncertainty": uncertainty,
        "segments": null_segments,
        "fold_block_ranges": fold_block_ranges,
        "block_parts": all_block_parts,
    }


def _day_blocks(close_ms: np.ndarray) -> tuple[np.ndarray, int]:
    days = close_ms // DAY_MS
    uniq, inv = np.unique(days, return_inverse=True)
    return inv.astype(np.int64), len(uniq)
