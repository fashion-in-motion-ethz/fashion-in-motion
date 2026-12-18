"""What code ran, and when: git commit + dirty state, UTC timestamps. Stored with every result."""
import datetime
import functools
import hashlib
import subprocess

from bench.result import REPO

# Results are written while the benchmark runs: they never make the code "dirty".
NOT_CODE = (":(exclude)bench/experiments",)


def utc(timestamp=None):
    """ISO 8601 UTC time of a unix timestamp (default now)."""
    when = datetime.datetime.fromtimestamp(timestamp, datetime.timezone.utc) if timestamp is not None else \
        datetime.datetime.now(datetime.timezone.utc)
    return when.isoformat(timespec="milliseconds")


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


@functools.cache
def git_state():
    """{"commit", "dirty", "diff_sha256", "dirty_files"} of the code that is running (computed once per process).
    diff_sha256 identifies the uncommitted changes (tracked diff + untracked files), so a dirty run is traceable."""
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "dirty": None}
    status = _git("status", "--porcelain", "--", ".", *NOT_CODE).splitlines()
    state = {"commit": commit.strip(), "dirty": bool(status)}
    if status:
        digest = hashlib.sha256(_git("diff", "HEAD", "--", ".", *NOT_CODE).encode())
        for path in sorted(_git("ls-files", "--others", "--exclude-standard", "--", ".", *NOT_CODE).splitlines()):
            digest.update(path.encode() + (REPO / path).read_bytes())
        state["diff_sha256"] = digest.hexdigest()
        state["dirty_files"] = [line[3:] for line in status]
    return state


def git_short():
    """'b1b558c' or 'b1b558c+dirty(3f2a9c1e)' for tables and logs."""
    s = git_state()
    if not s["commit"]:
        return "no git"
    return s["commit"][:7] + (f"+dirty({s['diff_sha256'][:8]})" if s["dirty"] else "")


def row_stamp():
    """Compact git state stored in every result row."""
    s = git_state()
    return {k: s.get(k) for k in ("commit", "dirty", "diff_sha256") if s.get(k) is not None}
