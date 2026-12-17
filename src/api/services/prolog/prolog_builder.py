"""Builds Prolog programs from rule sources and facts."""

from __future__ import annotations

import re
import logging

from .prolog_utils import PrologArg, sanitize_atom, format_arg, calculate_arity

logger = logging.getLogger(__name__)


class PrologBuilder:
    """Handles the construction of Prolog program text and term formatting.

    This class is responsible for translating Python-based knowledge graph
    representations and rule set metadata into valid Prolog source code.
    """

    def __init__(self, diagnostic_rules: str):
        """Initializes the PrologBuilder.

        Args:
            diagnostic_rules (str): The Prolog code used for the diagnostic
                engine to identify missing facts.
        """
        self.diagnostic_rules: str = diagnostic_rules

    def build_discontiguous_header(self, source: str) -> str:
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
        for clause in re.findall(r"(?s)(.*?\.)(?=\s|$)", clean):
            head = clause.split(":-", 1)[0].strip().rstrip(".").strip()
            match = re.fullmatch(
                r"([a-z][A-Za-z0-9_]*)\s*(?:\((.*)\))?", head, re.DOTALL
            )
            if match:
                name = match.group(1)
                args = match.group(2) or ""
                arity = calculate_arity(args)
                indicators.add(f"{name}/{arity}")

        if not indicators:
            return ""
        return ":- discontiguous " + ", ".join(sorted(indicators)) + ".\n"

    def build_program(
        self,
        source_text: str,
        facts: dict[str, list[list[PrologArg]]],
        external_predicates: set[tuple[str, int]],
    ) -> tuple[str, list[str]]:
        """Assembles the final Prolog program incorporating source, facts, and diagnostics.

        Args:
            source_text (str): The rule set source code.
            facts (dict[str, list[list[PrologArg]]]): Map of predicates to lists of argument rows.
            external_predicates (set[tuple[str, int]]): Signatures to be declared dynamic.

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
        header = self.build_discontiguous_header(source_text)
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
            + self.diagnostic_rules
        )

        return program_text, fact_terms
