"""Seeded Monte Carlo / permutation tests on closed-round OOS net returns.

Return model: r_i = net_pnl_i / equity_before_i from the compounded OOS chain.
Each simulation applies sampled returns multiplicatively to 100,000 USDT:
    equity_{k+1} = equity_k * (1 + r_k)
which matches fixed-fractional 1%-of-free-equity sizing and exactly reproduces
the observed chain when no resampling is applied.

Methods:
  iid_bootstrap       resample closed-round returns with replacement
  block_day           cluster-aware block bootstrap, blocks = UTC entry calendar day
                      (keeps correlated 4-symbol trades of a day together)
  block_month         block bootstrap with blocks = entry calendar month
  order_shuffle       random permutation of the same observed returns (tests path /
                      drawdown sensitivity to trade ordering; final level invariant)
  sign_permutation    random sign flip per trade (zero-mean null for net EV)
  day_block_sign      random sign flip per day block (zero-mean null preserving
                      intra-day cross-symbol correlation)
"""
from __future__ import annotations

import math

import numpy as np

DAY_MS = 86400000


def _period_key(ts_ms: int, kind: str) -> object:
    if kind == "day":
        return int(ts_ms // DAY_MS)
    if kind == "month":
        from datetime import datetime, timezone
        return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m")
    raise ValueError(kind)


def make_blocks(rounds: list[dict], kind: str) -> list[np.ndarray]:
    """Group observed r values in original (exit) order by entry day/month."""
    keys = [(_period_key(int(r["entry_ts_ms"]), kind), i) for i, r in enumerate(rounds)]
    order = sorted(range(len(rounds)), key=lambda i: (keys[i][0], i))
    blocks: list[np.ndarray] = []
    cur_k = None
    cur = []
    for i in order:
        k = keys[i][0]
        if cur_k is None or k == cur_k:
            cur.append(float(rounds[i]["ret_on_equity"]))
        else:
            blocks.append(np.asarray(cur, dtype=float))
            cur = [float(rounds[i]["ret_on_equity"])]
        cur_k = k
    if cur:
        blocks.append(np.asarray(cur, dtype=float))
    return blocks


def sample_blocks(rng: np.random.Generator, blocks: list[np.ndarray], N: int, S: int) -> np.ndarray:
    """Sample S block-bootstrap paths of length N (truncate to N trades)."""
    allv = np.concatenate(blocks).astype(float)
    lens = np.array([len(b) for b in blocks], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    out = np.empty((S, N), dtype=float)
    mean_len = max(float(lens.mean()), 1.0)
    base_k = max(1, int(math.ceil(N / mean_len * 1.3)) + 10)
    for s in range(S):
        k = base_k
        while True:
            idx = rng.integers(0, len(blocks), size=k)
            ln = lens[idx]
            if int(ln.sum()) >= N:
                break
            k = int(k * 1.5) + 10
        out_start = np.cumsum(ln) - ln
        block_start = np.repeat(starts[idx], ln)[:N]
        within = np.arange(N, dtype=np.int64) - np.repeat(out_start, ln)[:N]
        out[s] = allv[block_start + within]
    return out


def _path_arrays(E0: float, r_paths: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    S = r_paths.shape[0]
    wealth = E0 * np.cumprod(1.0 + r_paths, axis=1)
    eq = np.concatenate([np.full((S, 1), E0), wealth], axis=1)
    peak = np.maximum.accumulate(eq, axis=1)
    dd_pct = (1.0 - eq / np.maximum(peak, 1e-12)) * 100.0
    max_dd = dd_pct.max(axis=1)
    final = eq[:, -1]
    return final - E0, (final / E0 - 1.0) * 100.0, max_dd


def _summarize(E0: float, final_pnl: np.ndarray, final_ret: np.ndarray,
               max_dd: np.ndarray) -> dict:
    pct = lambda a: {
        "p5": float(np.percentile(a, 5)),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
    }
    return {
        "final_pnl": pct(final_pnl),
        "final_return_pct": pct(final_ret),
        "max_drawdown_pct": pct(max_dd),
        "prob_net_gt_0": float((final_pnl > 0).mean()),
        "prob_net_le_0": float((final_pnl <= 0).mean()),
        "prob_maxdd_gt_20pct": float((max_dd > 20.0).mean()),
        "prob_maxdd_gt_50pct": float((max_dd > 50.0).mean()),
        "prob_equity_le_0": float((final_pnl <= -E0).mean()),
    }


def _evaluate_with_rng(rng: np.random.Generator, E0: float, sample_fn, S: int,
                       n_trades: int, track_mean: bool, chunk: int) -> dict:
    finals, rets, dds = [], [], []
    means = []
    done = 0
    while done < S:
        c = min(chunk, S - done)
        r = sample_fn(rng, c)
        fp, fr, dd = _path_arrays(E0, r)
        finals.append(fp)
        rets.append(fr)
        dds.append(dd)
        if track_mean:
            means.append(r.mean(axis=1))
        done += c
    fp = np.concatenate(finals)
    fr = np.concatenate(rets)
    dd = np.concatenate(dds)
    out = _summarize(E0, fp, fr, dd)
    if track_mean:
        out["mean_return_per_trade"] = {
            "p5": float(np.percentile(np.concatenate(means), 5)),
            "p50": float(np.percentile(np.concatenate(means), 50)),
            "p95": float(np.percentile(np.concatenate(means), 95)),
        }
        out["_null_means"] = np.concatenate(means)
    return out


def _significance(obs_mean_r: float, null_means: np.ndarray, S: int) -> dict:
    p_ge = float((1 + int((null_means >= obs_mean_r).sum())) / (S + 1))
    p_le = float((1 + int((null_means <= obs_mean_r).sum())) / (S + 1))
    p_two = min(1.0, 2.0 * min(p_ge, p_le))
    if p_two < 0.05:
        verdict = "distinguishable_positive" if obs_mean_r > 0 else "distinguishable_negative"
    else:
        verdict = "not_distinguishable_from_zero"
    return {
        "observed_mean_return_per_trade": float(obs_mean_r),
        "p_value_null_ge_obs": p_ge,
        "p_value_null_le_obs": p_le,
        "p_value_two_sided": p_two,
        "verdict": verdict,
    }


def run_mc(series_name: str, rounds: list[dict], E0: float = 100000.0,
           n_sims: int = 2000, seed: int = 20261222) -> dict:
    r_obs = np.asarray([float(r["ret_on_equity"]) for r in rounds], dtype=float)
    N = int(len(r_obs))
    if N == 0:
        return {"series": series_name, "n_trades": 0, "error": "no trades"}
    # observed path stats
    obs_eq = E0 * np.concatenate([[1.0], np.cumprod(1.0 + r_obs)])
    obs_peak = np.maximum.accumulate(obs_eq)
    obs_maxdd = float((1.0 - obs_eq / np.maximum(obs_peak, 1e-12)).max() * 100.0)
    obs_final_pnl = float(obs_eq[-1] - E0)
    obs_final_ret = float((obs_eq[-1] / E0 - 1.0) * 100.0)
    observed = _summarize(E0, np.array([obs_final_pnl]), np.array([obs_final_ret]),
                          np.array([obs_maxdd]))
    mean_r = float(r_obs.mean())
    sd_r = float(r_obs.std(ddof=1)) if N > 1 else 0.0
    se = sd_r / math.sqrt(N) if N > 1 else 0.0
    t_stat = mean_r / se if se > 0 else 0.0
    p_normal_two = math.erfc(abs(t_stat) / math.sqrt(2.0)) if se > 0 else 1.0
    observed_block = {
        "n_trades": N,
        "observed_sum_net_pnl": float(sum(float(r["net_pnl"]) for r in rounds)),
        "observed_compounded_final_pnl_on_E0": float(observed["final_pnl"]["p50"]),
        "observed_compounded_return_pct": float(observed["final_return_pct"]["p50"]),
        "observed_compounded_max_dd_pct": float(observed["max_drawdown_pct"]["p50"]),
        "mean_return_per_trade": mean_r,
        "std_return_per_trade": sd_r,
        "net_expectancy_wilson_lb": float(mean_r - 1.96 * se),
        "t_stat": float(t_stat),
        "p_value_normal_two_sided": float(p_normal_two),
    }

    blocks_day = make_blocks(rounds, "day")
    blocks_month = make_blocks(rounds, "month")
    # day block id per trade position (rounds are in chain/exit order; sign test
    # assigns one sign per calendar day block in that order)
    day_key = [_period_key(int(r["entry_ts_ms"]), "day") for r in rounds]
    uniq_days = {k: i for i, k in enumerate(dict.fromkeys(day_key))}
    day_ids = np.asarray([uniq_days[k] for k in day_key], dtype=np.int64)
    n_days = len(uniq_days)

    def sampler_iid(rng, c):
        return rng.choice(r_obs, size=(c, N), replace=True)

    def sampler_block_day(rng, c):
        return sample_blocks(rng, blocks_day, N, c)

    def sampler_block_month(rng, c):
        return sample_blocks(rng, blocks_month, N, c)

    def sampler_order(rng, c):
        return np.stack([rng.permutation(r_obs) for _ in range(c)])

    def sampler_sign(rng, c):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(c, N))
        return r_obs[None, :] * signs

    def sampler_day_sign(rng, c):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(c, n_days))[:, day_ids]
        return r_obs[None, :] * signs

    methods = {}
    rng_seed = np.random.default_rng(seed)
    method_specs = [
        ("iid_bootstrap", sampler_iid, False),
        ("block_day", sampler_block_day, False),
        ("block_month", sampler_block_month, False),
        ("order_shuffle", sampler_order, False),
        ("sign_permutation", sampler_sign, True),
        ("day_block_sign_permutation", sampler_day_sign, True),
    ]
    for name, fn, track in method_specs:
        # deterministic per-method seed: draw a child seed from master rng
        child_seed = int(rng_seed.integers(0, 2**31 - 1))
        rng = np.random.default_rng(child_seed)
        res = _evaluate_with_rng(rng, E0, fn, n_sims, N, track, 200)
        if track:
            null_means = res.pop("_null_means")
            sig = _significance(mean_r, null_means, n_sims)
            res["null_zero_mean_check"] = sig
        res["method"] = name
        res["n_sims"] = int(n_sims)
        res["seed_used"] = int(child_seed)
        methods[name] = res

    # EV distinguishability summary (normal + sign permutation)
    sign_sig = methods["sign_permutation"]["null_zero_mean_check"]
    ev = {
        "mean_return_per_trade": mean_r,
        "t_stat": float(t_stat),
        "p_value_normal_two_sided": float(p_normal_two),
        "sign_permutation_p_two_sided": sign_sig["p_value_two_sided"],
        "day_block_sign_permutation_p_two_sided": methods["day_block_sign_permutation"]["null_zero_mean_check"]["p_value_two_sided"],
        "verdict": sign_sig["verdict"],
    }
    return {
        "series": series_name,
        "n_trades": N,
        "n_sims": int(n_sims),
        "seed": int(seed),
        "initial_equity": float(E0),
        "model": "equity_{k+1} = equity_k * (1 + r_k), r_k = net_pnl_k / equity_before_k",
        "observed": observed_block,
        "methods": methods,
        "net_ev_distinguishable_from_zero": ev,
    }
