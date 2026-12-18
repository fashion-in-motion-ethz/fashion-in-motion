"""Benchmark package. Loads secrets/.env (KEY=value lines) into the environment; real env vars win."""
import os
from pathlib import Path

SECRETS = Path(__file__).resolve().parents[1] / "secrets"   # gitignored: Inditex data, keys, local config

_env = SECRETS / ".env"
if _env.exists():
    for _line in _env.read_text().splitlines():
        _key, _sep, _value = _line.partition("=")
        _key, _value = _key.strip(), _value.split(" #")[0].strip().strip("\"'")
        if _sep and _value and not _key.startswith("#"):
            os.environ.setdefault(_key, _value)
