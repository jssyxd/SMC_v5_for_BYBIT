"""E2E research stack for the SMC v5 Bybit baseline.

The package is deliberately separate from the frozen clean-v1 research code in
``autoresearch/`` and ``bybit_lab/``.  It reuses the causal feature loaders,
the SMC execution simulator, the cost/funding overlay and the pack-window
contract rather than reimplementing them.
"""

__all__ = ["contracts", "config"]
