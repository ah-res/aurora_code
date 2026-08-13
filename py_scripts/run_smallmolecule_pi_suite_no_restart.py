"""Compatibility wrapper for the renamed forced-retrain large-system suite."""

from __future__ import annotations

from run_large_systems_pi_suite import main


if __name__ == "__main__":
    raise SystemExit(main())
