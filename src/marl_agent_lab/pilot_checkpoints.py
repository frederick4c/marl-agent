"""Read durable pilot checkpoints and recover charges from request traces."""
import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

from .experiment_files import write_text


@contextmanager
def lock(directory):
    with (directory / ".run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"pilot already running: {directory}") from exc
        yield


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1 or line.endswith("\n"):
                raise
    return rows


def save_task(path, row):
    rows = read_jsonl(path)
    rows.append(row)
    write_text(path, "".join(json.dumps(item) + "\n" for item in rows))


def request_trace_files(directory):
    return sorted(p for p in directory.rglob("events.jsonl") if p.is_file())


def trace_stage(path):
    for part in path.parts:
        if part.startswith("validation"):
            return "validation"
        if part.startswith("designer_"):
            return "designer"
        if part in ("credit", "confirmation", "calibration"):
            return part
        if part in ("screen_incumbent", "screen"):
            return "screening"
    raise ValueError(f"unrecognised pilot trace path: {path}")


def recover_spend(directory, spend):
    for path in request_trace_files(directory):
        spend.stage = trace_stage(path.relative_to(directory))
        pending = False
        for row in read_jsonl(path):
            event = row.get("event")
            if event == "api_request_start":
                if pending:
                    spend.observe("api_error", None)
                pending = True
            elif event in ("api_call", "api_error"):
                spend.observe(event, row.get("usage"))
                pending = False
        if pending:
            spend.observe("api_error", None)


def remap_saved_path(path, directory):
    path = Path(path)
    # Saved paths may refer to a checkout before it was moved.
    for index, part in enumerate(path.parts):
        if part == directory.name and index + 1 < len(path.parts):
            return directory.joinpath(*path.parts[index + 1:])
    return path
