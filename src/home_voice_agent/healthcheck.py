from __future__ import annotations

import sys
import urllib.request


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    url = args[0] if args else "http://127.0.0.1:8189/healthz"
    try:
        with urllib.request.urlopen(url, timeout=8.0) as resp:
            return 0 if 200 <= resp.status < 300 else 1
    except Exception:
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
