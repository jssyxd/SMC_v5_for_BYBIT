# Structured prompt 03 — Rolling walk-forward + purge/embargo training

**Task**: fit the meta-label/gate model causally on pre-cutoff history and freeze it.

**Protocol**:
1. Fold cutoff `T` = OOS boundary. Eligible samples must satisfy feature close `< T - purge` and outcome close `<= T - embargo` (≥4 bars / label horizon / hold time).
2. Rolling/expanding 12–24m history; recency window weights; uniqueness weights by label overlap concurrency.
3. Train / validation split: validation tail = last 1–3 months before `T`; choose base gate (`u_max, c_max, min_score`), variant, threshold and calibration on validation only.
4. Model constraints: small LightGBM/linear; ≤20 scale-free features; no raw price/EMA/ATR levels; calibrated probability; no same-H1 train + select + evaluate.
5. Freeze params hash, model seed, feature list and data snapshot; evaluate OOS once.
6. Reserve final 12m holdout; do not tune on it. Disclose any contract conflict.

**Outputs**: fold metadata, eligible/train/validation counts, params, selection metrics, frozen hash.
