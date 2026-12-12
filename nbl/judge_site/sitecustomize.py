"""Put this folder on PYTHONPATH and set NBL_JUDGE_VIA_OPENROUTER=1: every Python process (wsbench run and its
per-family judge subprocesses) then sends the Anthropic judge through OpenRouter (nbl/openrouter_judge.py)."""
import os
import sys

if os.environ.get("NBL_JUDGE_VIA_OPENROUTER") == "1":
    try:
        from nbl import openrouter_judge

        openrouter_judge.install()
    except ImportError as e:  # not a wsbench environment: leave it alone, but say so
        print(f"[nbl] judge via OpenRouter not installed: {e}", file=sys.stderr)
