from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

# We now import the robust models
from .models import PrologRule, PrologPredicate, PrologRuleAlternative, PrologTerm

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
    """Pure rendering of the new PrologPredicate model."""
    args_str = ", ".join(arg.value for arg in pred.args)
    return f"{pred.name}({args_str})"


# def render_prolog(rules: List[PrologRule]) -> str:
#     """Renders a list of PrologRule objects."""
#     clauses = []
#     for rule in rules:
#         head_str = render_predicate(rule.head)

#         # Render alternatives joined by ';' (OR)
#         alt_strings = []
#         for alt in rule.alternatives:
#             # Join predicates in an alternative by ',' (AND)
#             conj_str = " , ".join(render_predicate(p) for p in alt.predicates)
#             alt_strings.append(conj_str)

#         clause = f"{head_str} :- {' ; '.join(alt_strings)}." if alt_strings else f"{head_str}."
#         clauses.append(clause)

#     return "\n".join(clauses)


def render_prolog(rules: Sequence[PrologRule]) -> str:
    """Render each body alternative as a separate Prolog clause."""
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
    """Write text content atomically via a temporary file and atomic replacement."""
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


def atomic_write_json(path: Path, data: Any) -> None:
    """Serialize data to JSON and write atomically."""
    content = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    atomic_write_text(path, content)


# Note: RuleCompiler (for RuleIR) is kept as a utility but is not the
# primary path for the new extraction pipeline.
class RuleCompiler:
    # Map IR operators to Prolog syntax
    # OPERATOR_MAP = {
    #     "gt": ">",
    #     "gte": ">=",
    #     "lt": "<",
    #     "lte": "<=",
    #     "eq": "===",  # Prolog strict equality
    #     "neq": "\=\=",
    # }

    @staticmethod
    def compile_to_prolog(ir: RuleIR) -> str:
        """Converts IR to a strict Prolog string."""
        body_parts = []

        for cond in ir.body:
            if cond.comparison:
                op = OPERATOR_MAP[cond.comparison.operator]
                lhs = cond.comparison.left_hand_side
                rhs = cond.comparison.right_hand_side
                # Format: (lhs > rhs)
                body_parts.append(f"({lhs} {op} {rhs})")
            else:
                # Simple fact/predicate
                args_str = ", ".join(cond.arguments)
                body_parts.append(f"{cond.predicate}({args_str})")

        body_str = ", ".join(body_parts)
        return f"{ir.rule_name} :- {body_str}."
