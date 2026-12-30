#!/usr/bin/env python3
"""ATT3-P1b: confirm the session model with the provider's Models endpoint (GET /v1/models/{id}). NO inference request.

  python3 p1b_model_check.py          writes p1b_model_check.json next to this file and prints the verdict

Run by the user in a shell that holds the API credential the paid sessions will use (ANTHROPIC_API_KEY, or a profile
the SDK resolves). It makes exactly one request, `client.models.retrieve(MODEL)`: a metadata lookup, not a message.
The record keeps the returned model object and no credential. The core freeze requires a record without problems
(p1b_prices.check_problems)."""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p1b_prices as PR  # noqa: E402


def main(client=None):
    if client is None:
        import anthropic
        client = anthropic.Anthropic(max_retries=0, timeout=60)
    try:
        m = client.models.retrieve(PR.MODEL)
        model, err = (m.model_dump(mode="json") if hasattr(m, "model_dump") else dict(m)), None
    except Exception as x:  # noqa: BLE001  (not found, no access, no credential: all reported, none hidden)
        model, err = None, f"{type(x).__name__}: {x}"[:400]
    rec = {"schema": "att3.p1b.model_check.v1", "checked": time.strftime("%Y-%m-%d %H:%M:%S"), "endpoint": "GET /v1/models/" + PR.MODEL,
           "requested": PR.MODEL, "model": model, "error": err, "inference_requests": 0}
    rec["problems"] = PR.check_problems(rec)
    PR.MODEL_CHECK.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps({k: rec[k] for k in ("requested", "error", "problems")}, indent=1))
    print("model:", json.dumps({k: (model or {}).get(k) for k in ("id", "display_name", "max_input_tokens", "max_tokens", "lifecycle", "created_at")}))
    return 0 if not rec["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
