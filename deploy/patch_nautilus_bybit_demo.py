#!/usr/bin/env python3
"""Patch NautilusTrader's Bybit schemas for Demo Trading responses.

Bybit Demo Trading returns ``smpGroup`` as a string (for example ``"0"``)
in ``/v5/order/realtime`` and in the private order WebSocket stream, while
NautilusTrader 1.221 declares the field as ``int``.  msgspec then rejects the
whole order update/status report, so the execution engine cannot observe
fills or order status.  This script widens the annotation in the installed
package to ``int | str`` so Demo responses decode correctly.

The edit is idempotent and is run both by ``deploy/install_vps.sh`` and as a
systemd ``ExecStartPre`` hook.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

MARKER = "smpGroup: int | str"


def patch_files() -> tuple[list[str], list[str]]:
    import nautilus_trader

    root = pathlib.Path(nautilus_trader.__file__).resolve().parent / "adapters" / "bybit" / "schemas"
    changed: list[str] = []
    already: list[str] = []
    for name in ("order.py", "ws.py"):
        path = root / name
        if not path.exists():
            raise FileNotFoundError(f"missing Bybit schema: {path}")
        text = path.read_text(encoding="utf-8")
        patched, count = re.subn(
            r"(?m)^(\s*smpGroup:\s*)int(\s*)$",
            r"\1int | str\2",
            text,
        )
        if count:
            path.write_text(patched, encoding="utf-8")
            changed.append(str(path))
        elif MARKER in text:
            already.append(str(path))
        else:
            raise RuntimeError(f"unexpected smpGroup annotation in {path}")
    return changed, already


def verify_decode() -> None:
    """Decode a Demo-style order payload with smpGroup as a JSON string."""
    import msgspec
    from nautilus_trader.adapters.bybit.common.enums import (
        BybitOrderSide,
        BybitOrderStatus,
        BybitOrderType,
        BybitTimeInForce,
        BybitTriggerType,
    )
    from nautilus_trader.adapters.bybit.schemas.order import BybitOrder

    sample = {
        "orderId": "demo-order-id",
        "orderLinkId": "SMC5-DEMO-EN-0001",
        "symbol": "SOLUSDT",
        "price": "57.11",
        "qty": "123.6",
        "side": "Sell",
        "isLeverage": "",
        "positionIdx": 0,
        "orderStatus": "New",
        "cancelType": "UNKNOWN",
        "rejectReason": "EC_NoError",
        "leavesQty": "123.6",
        "leavesValue": "7058.8",
        "cumExecQty": "0",
        "cumExecValue": "0",
        "cumExecFee": "0",
        "timeInForce": "GTC",
        "orderType": "Limit",
        "stopOrderType": "UNKNOWN",
        "orderIv": "",
        "triggerPrice": "",
        "takeProfit": "",
        "stopLoss": "",
        "tpTriggerBy": "",
        "slTriggerBy": "",
        "triggerBy": "",
        "lastPriceOnCreated": "57.06",
        "reduceOnly": False,
        "closeOnTrigger": False,
        "smpType": "None",
        "smpGroup": "0",
        "smpOrderId": "",
        "tpLimitPrice": "0",
        "slLimitPrice": "0",
        "placeType": "",
        "createdTime": "1797945300259",
        "updatedTime": "1797945300259",
    }
    decoder = msgspec.json.Decoder(BybitOrder)
    decoded = decoder.decode(json.dumps(sample).encode("utf-8"))
    assert decoded.smpGroup == "0"
    # Touch the enums so an incompatible Nautilus install fails here.
    _ = (BybitOrderSide.SELL, BybitOrderStatus.NEW, BybitOrderType.LIMIT,
         BybitTimeInForce.GTC, BybitTriggerType.NONE)


def main() -> int:
    changed, already = patch_files()
    verify_decode()
    print(json.dumps({
        "ok": True,
        "changed": changed,
        "already": already,
        "marker": MARKER,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
