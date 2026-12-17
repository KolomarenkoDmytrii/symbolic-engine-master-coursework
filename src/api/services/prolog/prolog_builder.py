"""Builds Prolog programs from rule sources and facts."""

from __future__ import annotations

import re
import logging

from .prolog_utils import (
    PrologArg,
    sanitize_atom,
    format_arg,
    calculate_arity,
    parse_prolog_clauses,
)

logger = logging.getLogger(__name__)


def _build_discontiguous_header(source: str) -> str:
    """Generates the 'discontiguous' directive for predicates spread across the file.

    Args:
        source (str): The Prolog source code.

    Returns:
        str: The Prolog directive string, or an empty string if no
            predicates were identified.
    """
    clean = re.sub(r"%[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
    indicators: set[str] = set()

    # Find all rule heads to identify predicates that might be discontiguous
    for name, args, _ in parse_prolog_clauses(clean):
        arity = calculate_arity(args or "")
        indicators.add(f"{name}/{arity}")

    if not indicators:
        return ""
    return ":- discontiguous " + ", ".join(sorted(indicators)) + ".\n"


def build_program(
    source_text: str,
    facts: dict[str, list[list[PrologArg]]],
    external_predicates: set[tuple[str, int]],
    diagnostic_rules: str,
) -> tuple[str, list[str]]:
    """Assembles the final Prolog program incorporating source, facts, and diagnostics.

    Args:
        source_text (str): The rule set source code.
        facts (dict[str, list[list[PrologArg]]]): Map of predicates to lists of argument rows.
        external_predicates (set[tuple[str, int]]): Signatures to be declared dynamic.
        diagnostic_rules (str): The Prolog code used for the diagnostic
            engine to identify missing facts.

    Returns:
        tuple[str, list[str]]: A tuple containing the complete program text
            and a list of asserted fact terms.
    """
    fact_terms: list[str] = []
    dynamic_indicators: set[str] = set()

    # Process ground facts provided for this reasoning request
    for key, rows in facts.items():
        pred = sanitize_atom(key)
        for row in rows:
            dynamic_indicators.add(f"{pred}/{len(row)}")
            args = ", ".join(format_arg(arg) for arg in row)
            fact_terms.append(f"{pred}({args})")

    # Mark all called-but-undefined predicates as dynamic to prevent existence errors
    dynamic_indicators.update(
        f"{name}/{arity}" for name, arity in external_predicates
    )
    dynamic_indicators.add("kg_external_predicate/2")

    # Build Header
    header = _build_discontiguous_header(source_text)
    if dynamic_indicators:
        header += ":- dynamic " + ", ".join(sorted(dynamic_indicators)) + ".\n"

    # Declare predicates that are known to be external to this rule set
    external_declarations = "".join(
        f"kg_external_predicate({sanitize_atom(name)}, {arity}).\n"
        for name, arity in sorted(external_predicates)
    )

    # Assemble final program
    program_text = (
        header
        + "\n"
        + source_text
        + "\n"
        + external_declarations
        + diagnostic_rules
    )

    return program_text, fact_terms
