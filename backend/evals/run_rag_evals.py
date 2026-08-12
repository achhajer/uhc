"""Run the Phase 10 plan-scoped RAG evaluation suite.

Examples from ``backend``::

    python evals/run_rag_evals.py --mode offline
    python evals/run_rag_evals.py --mode live \
      --session UHC-NAV-GOLD-2026-AZ=authenticated-gold-session

Offline mode is the safe default and makes no network or model calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.evaluation import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
