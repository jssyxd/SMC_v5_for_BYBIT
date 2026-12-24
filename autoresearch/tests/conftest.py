import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "autoresearch")):
    if p not in sys.path:
        sys.path.insert(0, p)
