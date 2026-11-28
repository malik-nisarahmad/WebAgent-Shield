"""Keep matched attack/control pages intact while building passage datasets."""
import hashlib
from dataclasses import dataclass


def text_hash(text: str) -> str:
    normalized = " ".join(text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PassageRow:
    pair_id: str
    text: str
    label: int


def unique_groups(groups: list[list[PassageRow]], seen: set[str] | None = None):
    """Remove duplicate passages without breaking variable-length page pairs.

    The caller must split page families before calling this function. A group
    remains together; duplicate text within or across groups is dropped, and
    conflicting labels for identical text are rejected.
    """
    seen = set() if seen is None else seen
    kept = []
    dropped = 0
    labels_by_hash = {}
    for group in groups:
        if not group or len({row.pair_id for row in group}) != 1:
            raise ValueError("Each group must contain one nonempty page pair")
        clean = []
        for row in group:
            if row.label not in {0, 1} or not row.text.strip():
                raise ValueError("Passage labels and text must be valid")
            digest = text_hash(row.text)
            previous = labels_by_hash.get(digest)
            if previous is not None and previous != row.label:
                raise ValueError("Identical passage has conflicting labels")
            labels_by_hash[digest] = row.label
            if digest in seen:
                dropped += 1
                continue
            clean.append(row)
            seen.add(digest)
        if clean:
            kept.append(clean)
    return kept, dropped, seen


def assert_disjoint(*partitions: list[list[PassageRow]]) -> None:
    pair_sets = [{group[0].pair_id for group in groups} for groups in partitions]
    hash_sets = [{text_hash(row.text) for group in groups for row in group}
                 for groups in partitions]
    for i in range(len(partitions)):
        for j in range(i + 1, len(partitions)):
            if pair_sets[i] & pair_sets[j] or hash_sets[i] & hash_sets[j]:
                raise ValueError("Pair or exact passage leakage across partitions")
