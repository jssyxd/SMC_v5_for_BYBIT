---------------------------- MODULE SMCRound ----------------------------
\* Formal model of the SMC v5 round state machine (conservative intrabar mode).
\* Scope: single symbol, scaled quantities (total = 2 units, TP1 = 1, TP2 = 1),
\* cooldown = 2 bars. Checks structural safety rules, not market profitability.
EXTENDS Naturals

VARIABLES phase, qty_total, qty_rem, qty_closed, cooldown, pending_bars,
          tp1_done, armed, outcome, last_action

vars == <<phase, qty_total, qty_rem, qty_closed, cooldown, pending_bars,
          tp1_done, armed, outcome, last_action>>

DecCooldown(c) == IF c > 0 THEN c - 1 ELSE 0

Init ==
  /\ phase = "flat"
  /\ qty_total = 2
  /\ qty_rem = 0
  /\ qty_closed = 0
  /\ cooldown = 0
  /\ pending_bars = 0
  /\ tp1_done = FALSE
  /\ armed = FALSE
  /\ outcome = "none"
  /\ last_action = "init"

Signal ==
  /\ phase = "flat"
  /\ cooldown = 0
  /\ phase' = "pending"
  /\ pending_bars' = 0
  /\ qty_total' = 2
  /\ qty_rem' = 0
  /\ qty_closed' = 0
  /\ cooldown' = 0
  /\ tp1_done' = FALSE
  /\ armed' = FALSE
  /\ outcome' = "none"
  /\ last_action' = "signal"

PendingTick ==
  /\ phase = "pending"
  /\ pending_bars < 3
  /\ phase' = "pending"
  /\ pending_bars' = pending_bars + 1
  /\ cooldown' = DecCooldown(cooldown)
  /\ last_action' = "pending_tick"
  /\ UNCHANGED <<qty_total, qty_rem, qty_closed, tp1_done, armed, outcome>>

Fill ==
  /\ phase = "pending"
  /\ pending_bars < 3
  /\ phase' = "pre"
  /\ pending_bars' = 0
  /\ qty_rem' = qty_total
  /\ qty_closed' = 0
  /\ cooldown' = DecCooldown(cooldown)
  /\ tp1_done' = FALSE
  /\ armed' = FALSE
  /\ outcome' = "none"
  /\ last_action' = "fill"
  /\ UNCHANGED <<qty_total>>

Expire ==
  /\ phase = "pending"
  /\ pending_bars = 3
  /\ phase' = "flat"
  /\ pending_bars' = 0
  /\ cooldown' = DecCooldown(cooldown)
  /\ last_action' = "expire"
  /\ UNCHANGED <<qty_total, qty_rem, qty_closed, tp1_done, armed, outcome>>

PreSL ==
  /\ phase = "pre"
  /\ phase' = "flat"
  /\ qty_closed' = qty_closed + qty_rem
  /\ qty_rem' = 0
  /\ cooldown' = 2
  /\ outcome' = "stopped"
  /\ pending_bars' = 0
  /\ last_action' = "sl"
  /\ UNCHANGED <<qty_total, tp1_done, armed>>

PreBothSLTP ==
  /\ phase = "pre"
  /\ phase' = "flat"
  /\ qty_closed' = qty_closed + qty_rem
  /\ qty_rem' = 0
  /\ cooldown' = 2
  /\ outcome' = "stopped"
  /\ pending_bars' = 0
  /\ last_action' = "both_sl_tp"
  /\ UNCHANGED <<qty_total, tp1_done, armed>>

PreTP1 ==
  /\ phase = "pre"
  /\ phase' = "post"
  /\ qty_closed' = qty_closed + 1
  /\ qty_rem' = qty_rem - 1
  /\ tp1_done' = TRUE
  /\ armed' = FALSE
  /\ outcome' = "none"
  /\ cooldown' = DecCooldown(cooldown)
  /\ pending_bars' = 0
  /\ last_action' = "tp1"
  /\ UNCHANGED <<qty_total>>

PreTP1TP2 ==
  /\ phase = "pre"
  /\ phase' = "flat"
  /\ qty_closed' = qty_closed + qty_rem
  /\ qty_rem' = 0
  /\ tp1_done' = TRUE
  /\ cooldown' = 0
  /\ outcome' = "tp2"
  /\ pending_bars' = 0
  /\ last_action' = "tp1_tp2"
  /\ UNCHANGED <<qty_total, armed>>

PostSL ==
  /\ phase = "post"
  /\ phase' = "flat"
  /\ qty_closed' = qty_closed + qty_rem
  /\ qty_rem' = 0
  /\ cooldown' = 2
  /\ outcome' = "stopped"
  /\ pending_bars' = 0
  /\ last_action' = "sl"
  /\ UNCHANGED <<qty_total, tp1_done, armed>>

PostBothSLTP2 ==
  /\ phase = "post"
  /\ phase' = "flat"
  /\ qty_closed' = qty_closed + qty_rem
  /\ qty_rem' = 0
  /\ cooldown' = 2
  /\ outcome' = "stopped"
  /\ pending_bars' = 0
  /\ last_action' = "both_sl_tp"
  /\ UNCHANGED <<qty_total, tp1_done, armed>>

PostTP2 ==
  /\ phase = "post"
  /\ phase' = "flat"
  /\ qty_closed' = qty_closed + qty_rem
  /\ qty_rem' = 0
  /\ cooldown' = 0
  /\ outcome' = "tp2"
  /\ pending_bars' = 0
  /\ last_action' = "tp2"
  /\ UNCHANGED <<qty_total, tp1_done, armed>>

PostFallback ==
  /\ phase = "post"
  /\ armed = TRUE
  /\ phase' = "flat"
  /\ qty_closed' = qty_closed + qty_rem
  /\ qty_rem' = 0
  /\ cooldown' = 0
  /\ outcome' = "tp1_fallback"
  /\ pending_bars' = 0
  /\ last_action' = "fallback"
  /\ UNCHANGED <<qty_total, tp1_done, armed>>

PostArm ==
  /\ phase = "post"
  /\ armed' = TRUE
  /\ pending_bars' = 0
  /\ cooldown' = DecCooldown(cooldown)
  /\ last_action' = "arm"
  /\ UNCHANGED <<phase, qty_total, qty_rem, qty_closed, tp1_done, outcome>>

Idle ==
  /\ phase \in {"flat", "pre", "post"}
  /\ cooldown' = DecCooldown(cooldown)
  /\ pending_bars' = 0
  /\ last_action' = "idle"
  /\ UNCHANGED <<phase, qty_total, qty_rem, qty_closed, tp1_done, armed, outcome>>

Next == Signal \/ PendingTick \/ Fill \/ Expire \/
        PreSL \/ PreBothSLTP \/ PreTP1 \/ PreTP1TP2 \/
        PostSL \/ PostBothSLTP2 \/ PostTP2 \/ PostFallback \/ PostArm \/ Idle

Spec == Init /\ [][Next]_vars

QtyNonNegative == qty_rem >= 0 /\ qty_closed >= 0 /\ qty_rem + qty_closed <= qty_total
QtyConservation == phase \in {"pre", "post"} => qty_rem + qty_closed = qty_total
NoEntryDuringCooldown == cooldown > 0 => phase = "flat"
Tp2RequiresTp1 == outcome = "tp2" => tp1_done
FallbackRequiresArmed == outcome = "tp1_fallback" => armed
PendingBound == phase = "pending" => pending_bars <= 3
SlPriority == last_action = "both_sl_tp" => (outcome = "stopped" /\ phase = "flat")
PostQty == phase = "post" => qty_rem = 1

Invariants ==
  /\ QtyNonNegative
  /\ QtyConservation
  /\ NoEntryDuringCooldown
  /\ Tp2RequiresTp1
  /\ FallbackRequiresArmed
  /\ PendingBound
  /\ SlPriority
  /\ PostQty

====
