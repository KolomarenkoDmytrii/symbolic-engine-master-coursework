"""Utils for building and compiling extracted Prolog rules into Prolog code."""

from __future__ import annotations

from typing import Sequence

import json
import os
import tempfile
from pathlib import Path

from .models import PrologRule, PrologPredicate, ProvenanceRecord

# Map extracted operators to Prolog symbols
# Note: 'eq' in our schema maps to '==' (arithmetic equality) or '=' (unification)
# We use '==' for logic matching and '=:=' for arithmetic.
OPERATOR_MAP = {
    "gt": ">",
    "gte": ">=",
    "lt": "<",
    "lte": "=<",
    "eq": "=:=",
    "neq": r"=\=",
}


def render_predicate(pred: PrologPredicate) -> str:
    """Pure rendering of the new PrologPredicate model.

    Args:
        pred (PrologPredicate): A `PrologPredicate` object that contains a Prolog predicate.
    """
    args_str = ", ".join(arg.value for arg in pred.args)
    return f"{pred.name}({args_str})"


def render_prolog(rules: Sequence[PrologRule]) -> str:
    """
    Render a sequence of PrologRule objects into a string of Prolog clauses.

    Each rule is processed as follows:
    - If the rule has no alternatives, it is rendered as a Prolog fact.
    - If the rule has alternatives, each alternative is rendered as a separate
      Prolog clause (Head :- Body), effectively implementing a logical OR.
    - Body predicates within an alternative are joined by commas (logical AND).

    Args:
        rules (Sequence[PrologRule]): A sequence of rules to be rendered.

    Returns:
        str: A newline-separated string containing the resulting Prolog clauses.
    """
    clauses: list[str] = []

    for rule in rules:
        head = render_predicate(rule.head)

        # No alternatives means a fact.
        if not rule.alternatives:
            clauses.append(f"{head}.")
            continue

        for alternative in rule.alternatives:
            # An empty body is a fact. Model validation prevents mixing it
            # with other alternatives.
            if not alternative.predicates:
                clauses.append(f"{head}.")
                continue

            body = ", ".join(
                render_predicate(predicate) for predicate in alternative.predicates
            )
            clauses.append(f"{head} :- {body}.")

    return "\n".join(clauses)


def atomic_write_text(path: Path, content: str) -> None:
    """Write text content atomically via a temporary file and atomic replacement.

    Args:
        path (Path): A path of the file to write.
        content (str): A text that must be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_file.write(content)
            temporary_path = Path(temporary_file.name)

        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def atomic_write_provenance(path: Path, data: ProvenanceRecord) -> None:
    """Serialize data to JSON and write atomically.

    Args:
        path (Path): Destination path for the provenance JSON file.
        data (ProvenanceRecord): Provenance record to serialize.
    """
    content = (
        json.dumps(data.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
    )
    atomic_write_text(path, content)
