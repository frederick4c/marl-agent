"""Write experiment metadata and prompt snapshots."""
import hashlib
import json
from pathlib import Path
from uuid import uuid4

ROLES = ("planner", "verifier", "executor")


def write_text(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(value, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def snapshot(directory, prompts, *, reuse=False):
    directory.mkdir(parents=True, exist_ok=reuse)
    hashes = {}
    for role in ROLES:
        path = directory / f"{role}.txt"
        if reuse and path.exists():
            if path.read_text(encoding="utf-8") != prompts[role]:
                raise ValueError(f"checkpoint prompt differs: {path}")
        else:
            write_text(path, prompts[role])
        hashes[role] = hashlib.sha256(prompts[role].encode()).hexdigest()
    write_json(directory / "hashes.json", hashes)
    return hashes
