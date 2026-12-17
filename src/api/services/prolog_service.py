"""Service for executing Prolog reasoning queries over Knowledge Graph facts."""

from __future__ import annotations

from typing import Any

import logging
import re

from .prolog.kg_mapper import KGMapper, collect_body_calls, collect_head_signatures
from .prolog.prolog_builder import build_program
from .prolog.prolog_engine import execute_prolog_query, DIAGNOSTIC_RULES
from .prolog.prolog_utils import (
    PrologArg,
    sanitize_atom,
    format_arg,
    calculate_arity,
    parse_prolog_clauses,
)

from ..schemas import ReasoningRequest, ProofResponse, ProofAtom

logger = logging.getLogger(__name__)


def _prepare_goal(request: ReasoningRequest) -> tuple[str, tuple[str, int]]:
    """Sanitizes and formats the reasoning goal into a Prolog-compatible string and signature.

    Args:
        request (ReasoningRequest): The request containing the goal details.

    Returns:
        tuple[str, tuple[str, int]]: A tuple of (formatted_goal_string, goal_signature).
    """
    predicate = sanitize_atom(request.goal.predicate)
    subj_formatted = format_arg(request.goal.subject)
    obj_formatted = format_arg(request.goal.object)
    goal_str = f"{predicate}({subj_formatted}, {obj_formatted})"
    return goal_str, (predicate, 2)


def _handle_execution_result(result: dict[str, Any]) -> ProofResponse:
    """Analyzes the Prolog engine's output to determine if the goal was proved 
    or identify missing facts.

    Args:
        result (dict[str, Any]): The result dictionary from the Prolog engine.

    Returns:
        ProofResponse: The final response indicating the outcome of the reasoning.
    """
    if result["solutions"]:
        return ProofResponse(
            execution_status="ok",
            outcome="proved",
            proved=True,
            proof=[],
            missing_facts=[],
        )

    missing = [
        ProofAtom(predicate=item["predicate"], args=item["args"])
        for item in result["missing_facts"]
    ]

    if missing:
        return ProofResponse(
            execution_status="ok",
            outcome="unknown",
            proved=False,
            missing_facts=missing,
        )

    return ProofResponse(
        execution_status="ok",
        outcome="not_proved",
        proved=False,
        missing_facts=[],
    )


def _normalize_facts(facts: dict[str, Any]) -> dict[str, list[list[PrologArg]]]:
    """Converts raw request facts into a standardized list-of-lists format for the program builder.

    Args:
        facts (dict[str, Any]): The raw facts from the reasoning request.

    Returns:
        dict[str, list[list[PrologArg]]]: Normalized facts mapping predicate names to
            lists of argument lists.
    """
    formatted_facts: dict[str, list[list[PrologArg]]] = {}
    for key, value in facts.items():
        if isinstance(value, list) and value and isinstance(value[0], list):
            formatted_facts[key] = value
        else:
            formatted_facts[key] = [value] if isinstance(value, list) else [[value]]
    return formatted_facts


class PrologService:
    """Orchestrates the execution of Prolog reasoning by coordinating KG mapping
    and engine execution.

    Attributes:
        mapper (KGMapper): Handles resolution of rule sets and KG predicate signatures.
        builder (PrologBuilder): Handles construction of Prolog program text.
    """

    def __init__(
        self,
        rule_index: dict[str, str],
        provenance_index: dict[str, str] | None = None,
        entity_labels: list[str] | tuple[str, ...] = (),
        relation_labels: list[str] | tuple[str, ...] = (),
    ) -> None:
        """Initializes the PrologService and its helper components.

        Args:
            rule_index (dict[str, str]): Mapping of rule set IDs to their file paths.
            provenance_index (dict[str, str] | None): Mapping of rule set IDs to provenance paths.
            entity_labels (list[str] | tuple[str, ...]): Labels for unary predicates.
            relation_labels (list[str] | tuple[str, ...]): Labels for binary predicates.
        """
        self.mapper = KGMapper(
            rule_index=rule_index,
            provenance_index=provenance_index or {},
            entity_labels=list(entity_labels),
            relation_labels=list(relation_labels),
        )

    def execute_reasoning(self, request: ReasoningRequest) -> ProofResponse:
        """Processes a reasoning request to prove a goal given a set of facts.

        Args:
            request (ReasoningRequest): The request containing rule set ID, goal, and facts.

        Returns:
            ProofResponse: The result of the reasoning process including outcome and missing facts.
        """
        rule_path = self.mapper.resolve_rule_path(request.rule_set_id)
        if rule_path is None:
            return ProofResponse(
                execution_status="error",
                outcome="error",
                proved=False,
                error=f"Rule set {request.rule_set_id!r} not found.",
            )

        goal_str, goal_signature = _prepare_goal(request)

        try:
            source_text = rule_path.read_text(encoding="utf-8")

            kg_predicates, undefined_candidates = self._prepare_program_inputs(
                request.rule_set_id, source_text, goal_signature
            )

            formatted_facts = _normalize_facts(request.facts)

            program_text, fact_terms = build_program(
                source_text=source_text,
                facts=formatted_facts,
                external_predicates=kg_predicates,
                diagnostic_rules=DIAGNOSTIC_RULES,
            )

            logger.info("Executing reasoning query: %s", goal_str)
            result = execute_prolog_query(
                program_text=program_text,
                fact_terms=fact_terms,
                undefined_candidates=undefined_candidates,
                goal=goal_str,
            )

            return _handle_execution_result(result)

        except TimeoutError as e:
            return ProofResponse(
                execution_status="error",
                outcome="error",
                proved=False,
                error=str(e),
            )
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.exception("Reasoning execution failed")
            return ProofResponse(
                execution_status="error",
                outcome="error",
                proved=False,
                error=str(e),
            )

    def get_predicate_signatures(
        self, rule_set_id: str
    ) -> dict[str, dict[str, list[str]]]:
        """Extracts available predicates and their values from a rule set.

        Args:
            rule_set_id (str): The ID of the rule set to analyze.

        Returns:
            dict[str, dict[str, list[str]]]: A map of predicate names to their
                arity and sorted list of values.
        """
        rule_path = self.mapper.resolve_rule_path(rule_set_id)
        if rule_path is None:
            return {}

        source = rule_path.read_text(encoding="utf-8")
        clean = re.sub(r"%[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)

        signatures: dict[str, dict[str, Any]] = {}
        for name, args_raw_or_none, _ in parse_prolog_clauses(clean):
            args_raw = args_raw_or_none or ""
            arity = calculate_arity(args_raw)

            if name not in signatures:
                signatures[name] = {"arity": arity, "values": set()}

            for arg in args_raw.split(","):
                arg = arg.strip()
                if arg and not arg[0].isupper():
                    signatures[name]["values"].add(arg.strip("'"))

        return {
            name: {"arity": data["arity"], "values": sorted(list(data["values"]))}
            for name, data in signatures.items()
        }

    def _prepare_program_inputs(
        self, rule_set_id: str, source_text: str, goal_signature: tuple[str, int]
    ) -> tuple[set[tuple[str, int]], list[tuple[str, int]]]:
        """Identifies KG predicates and undefined candidates required for the Prolog program.

        Args:
            rule_set_id (str): The ID of the rule set.
            source_text (str): The source code of the Prolog rules.
            goal_signature (tuple[str, int]): The signature of the goal being queried.

        Returns:
            tuple[list[tuple[str, int]], list[tuple[str, int]]]: A tuple containing
                the list of KG predicates and the list of sorted undefined candidates.
        """
        kg_predicates = self.mapper.get_kg_predicates_for_rule(
            rule_set_id,
            source_text,
            goal_signature,
        )
        defined_heads = collect_head_signatures(source_text)
        body_calls = collect_body_calls(source_text)
        undefined_candidates = sorted(list(body_calls - defined_heads))
        return kg_predicates, undefined_candidates
