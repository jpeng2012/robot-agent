"""AG006: a small research memory kept BESIDE the executable capability registry (it does not replace it).

An entry is a structured record of something learned in an experiment, with the evidence it rests on. Four kinds:
  episodic    what happened in one experiment (facts of one task family; not offered to other families)
  knowledge   a lesson supported across relevant tests, with stated applicability
  negative    a hypothesis tested and rejected under stated conditions
  procedure   a pointer to an executable artifact in the capability registry (the code itself stays in the registry)
Evidence status: untested | infrastructure_failure | rejected | locally_validated | end_to_end_validated.
Nothing is promoted automatically: an entry is admitted by `check`, which requires evidence references that exist.
Retrieval is deterministic: tag overlap, then status, then id. No embedding, no model call."""
import json
from pathlib import Path

KINDS = ("episodic", "knowledge", "negative", "procedure")
STATUS = ("untested", "infrastructure_failure", "rejected", "locally_validated", "end_to_end_validated")
REQUIRED = ("id", "kind", "source_family", "source_experiments", "applicability", "tags", "failure_signature", "diagnosis", "strategy", "evidence", "limitations", "status", "verification_history")
USABLE = ("locally_validated", "end_to_end_validated")


def check(entry: dict, root: Path | None = None) -> list[str]:
    """Reasons an entry may not be admitted (empty list: admitted)."""
    bad = [f"missing field {k}" for k in REQUIRED if k not in entry]
    if bad:
        return bad
    if entry["kind"] not in KINDS:
        bad.append(f"kind must be one of {KINDS}")
    if entry["status"] not in STATUS:
        bad.append(f"status must be one of {STATUS}")
    if not entry["evidence"]:
        bad.append("an entry must cite evidence")
    for ev in entry["evidence"]:
        if not isinstance(ev, dict) or not ev.get("ref") or not ev.get("shows"):
            bad.append("each evidence item needs `ref` (a file in the repository) and `shows`")
        elif root is not None and not (Path(root) / ev["ref"]).exists():
            bad.append(f"evidence file not found: {ev['ref']}")
    if entry["kind"] == "knowledge" and entry["status"] not in USABLE:
        bad.append("knowledge must be at least locally validated; record an unverified idea as untested and it will not be retrieved")
    if entry["kind"] == "negative" and entry["status"] != "rejected":
        bad.append("a negative finding has status `rejected` and states the conditions it was tested under")
    if not entry["verification_history"]:
        bad.append("verification_history must say how and where the entry was checked")
    return bad


class ResearchMemory:
    def __init__(self, path, root=None):
        self.path, self.root = Path(path), Path(root) if root else None
        self.entries = json.loads(self.path.read_text())["entries"] if self.path.exists() else []

    def admit(self, entry: dict) -> list[str]:
        bad = check(entry, self.root)
        if not bad and any(e["id"] == entry["id"] for e in self.entries):
            bad = ["an entry with this id exists; add a new version id instead of overwriting"]
        if not bad:
            self.entries.append(entry)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"entries": self.entries}, indent=1) + "\n")
        return bad

    def retrieve(self, tags, target_family, kinds=("knowledge", "negative"), limit=8):
        """Entries usable for work on `target_family`: knowledge and negative findings whose tags overlap the query.
        Episodic entries and anything about another family only are never returned for a different family; untested and
        infrastructure-failure entries are never returned as lessons."""
        tags, out = set(tags), []
        for e in self.entries:
            if e["kind"] not in kinds or (e["kind"] == "knowledge" and e["status"] not in USABLE):
                continue
            scope = e["applicability"].get("families", "any")
            if scope != "any" and target_family not in scope:
                continue
            overlap = len(tags & set(e["tags"]))
            if overlap:
                out.append((-overlap, -STATUS.index(e["status"]), e["id"], e))
        return [e for *_, e in sorted(out, key=lambda x: x[:3])][:limit]


def render(entries) -> str:
    """Plain text for a prompt: what was seen, what it turned out to be, what helped, how sure, and where it may not hold."""
    lines = []
    for e in entries:
        lines.append(f"[{e['id']}] ({e['kind']}, {e['status'].replace('_', ' ')}; from {e['source_family']}, {', '.join(e['source_experiments'])})\n"
                     f"  Seen: {e['failure_signature']}\n  Cause: {e['diagnosis']}\n  What helped: {e['strategy']}\n  May not hold when: {e['limitations']}")
    return "\n".join(lines)
