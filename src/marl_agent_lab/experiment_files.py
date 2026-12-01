"""Write experiment metadata and prompt snapshots."""
import hashlib
import json
from pathlib import Path

ROLES = ("planner", "verifier", "executor")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def snapshot(directory, prompts):
    directory.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for role in ROLES:
        (directory / f"{role}.txt").write_text(prompts[role], encoding="utf-8")
        hashes[role] = hashlib.sha256(prompts[role].encode()).hexdigest()
    write_json(directory / "hashes.json", hashes)
    return hashes
