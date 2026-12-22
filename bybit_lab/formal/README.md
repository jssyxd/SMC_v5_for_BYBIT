# TLA+ model — SMC v5 round state machine

`SMCRound.tla` models the conservative intrabar round state machine (single symbol,
scaled qty 2 = TP1 1 + TP2 1, cooldown 2) and checks:
- quantity conservation / non-negativity,
- no entry while cooldown > 0,
- TP2 outcome requires TP1 filled,
- TP1 fallback requires armed after price beyond TP1,
- pending order expiry bound (<= 3 bars),
- SL priority when SL and TP are touched in the same bar,
- post-TP1 remaining quantity is exactly the TP2 slice.

Command (TLC 2.19, tla2tools v1.7.4):

```bash
java -XX:+UseParallelGC -cp /tmp/tla2tools.jar tlc2.TLC -cleanup -config SMCRound.cfg SMCRound.tla
```

Result 2026-12-22: `Model checking completed. No error has been found.`
75 states generated, 32 distinct states, depth 8, 0 states left on queue.

Limits: model is structural only, not market P&L; quantity and cooldown values are scaled
down; Nautilus optimistic intrabar mode (TP first) is intentionally not modeled here.
