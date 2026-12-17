"""Logic for mapping rule sets to Knowledge Graph predicate signatures."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Optional

from .prolog_utils import calculate_arity, sanitize_atom

logger = logging.getLogger(__name__)


def collect_body_calls(source: str) -> set[tuple[str, int]]:
    """Statically analyzes Prolog source to find predicates called in rule bodies.

    Args:
        source (str): The Prolog source code.

    Returns:
        set[tuple[str, int]]: A set of signatures called in bodies.
    """
    clean = re.sub(r"%[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
    calls: set[tuple[str, int]] = set()
    for clause in re.findall(r"(?s)(.*?\.)(?=\s|$)", clean):
        if ":-" not in clause:
            continue
        body = clause.split(":-", 1)[1]
        for name, args in re.findall(
            r"(?<![A-Za-z0-9_])([a-z][A-Za-z0-9_]*)\s*\(((?:[^()]|\([^()]*\))*)\)",
            body,
        ):
            calls.add((name, calculate_arity(args)))
    return calls


def collect_head_signatures(source: str) -> set[tuple[str, int]]:
    """Statically analyzes Prolog source to find defined rule heads.

    Args:
        source (str): The Prolog source code.

    Returns:
        set[tuple[str, int]]: A set of signatures defined in the source.
    """
    clean = re.sub(r"%[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
    signatures: set[tuple[str, int]] = set()
    for clause in re.findall(r"(?s)(.*?\.)(?=\s|$)", clean):
        head = clause.split(":-", 1)[0].strip().rstrip(".").strip()
        match = re.fullmatch(r"([a-z][A-Za-z0-9_]*)\s*(?:\((.*)\))?", head, re.DOTALL)
        if match:
            name = match.group(1)
            args = match.group(2) or ""
            signatures.add((name, calculate_arity(args)))
    return signatures


def _normalize_id(rule_set_id: str) -> str:
    """Normalizes a rule set ID by removing extensions.

    Args:
        rule_set_id (str): The ID to normalize.

    Returns:
        str: The normalized ID.
    """
    return Path(rule_set_id).stem if "." in rule_set_id else rule_set_id


def _parse_predicate_signatures(data: dict) -> set[tuple[str, int]]:
    """Extracts predicate signatures from the provenance JSON data.

    Args:
        data (dict): The parsed provenance JSON.

    Returns:
        set[tuple[str, int]]: A set of (name, arity) tuples.
    """
    entries = data.get("external_predicates") or data.get("kg_predicates", [])
    signatures: set[tuple[str, int]] = set()

    if isinstance(entries, dict):
        for name, arity in entries.items():
            if isinstance(arity, int):
                signatures.add((str(name), arity))
        return signatures

    if not isinstance(entries, list):
        return signatures

    for entry in entries:
        if isinstance(entry, str):
            match = re.fullmatch(r"([a-z][A-Za-z0-9_]*)/(\d+)", entry)
            if match:
                signatures.add((match.group(1), int(match.group(2))))
        elif isinstance(entry, dict):
            name = entry.get("name") or entry.get("predicate")
            arity = entry.get("arity")
            if isinstance(name, str) and isinstance(arity, int):
                signatures.add((name, arity))

    return signatures


class KGMapper:
    """Handles the resolution of rule sets to their associated KG predicate signatures.

    Attributes:
        rule_index (dict[str, str]): Mapping of rule set IDs to their file paths.
        provenance_index (dict[str, str]): Mapping of rule set IDs to their provenance JSON paths.
        entity_labels (list[str]): Labels used for unary predicates.
        relation_labels (list[str]): Labels used for binary predicates.
    """

    def __init__(
        self,
        rule_index: dict[str, str],
        provenance_index: dict[str, str],
        entity_labels: list[str],
        relation_labels: list[str],
    ) -> None:
        """Initializes the KGMapper.

        Args:
            rule_index (dict[str, str]): Mapping of rule set IDs to their file paths.
            provenance_index (dict[str, str]):
                Mapping of rule set IDs to their provenance JSON paths.
            entity_labels (list[str]): Labels used for unary predicates.
            relation_labels (list[str]): Labels used for binary predicates.
        """
        self.rule_index: dict[str, str] = rule_index
        self.provenance_index: dict[str, str] = provenance_index
        self.entity_labels: list[str] = entity_labels
        self.relation_labels: list[str] = relation_labels

    def resolve_rule_path(self, rule_set_id: str) -> Optional[Path]:
        """Resolves a rule set ID to a Path on disk.

        Args:
            rule_set_id (str): The ID of the rule set.

        Returns:
            Optional[Path]: The Path object if found, otherwise None.
        """
        normalized = _normalize_id(rule_set_id)
        path_str = self.rule_index.get(normalized) or self.rule_index.get(rule_set_id)
        return Path(path_str) if path_str else None

    def resolve_provenance_path(self, rule_set_id: str) -> Optional[Path]:
        """Resolves a rule set ID to its corresponding provenance JSON Path.

        Args:
            rule_set_id (str): The ID of the rule set.

        Returns:
            Optional[Path]: The Path object if found, otherwise None.
        """
        normalized = _normalize_id(rule_set_id)
        path_str = self.provenance_index.get(normalized) or self.provenance_index.get(
            rule_set_id
        )
        return Path(path_str) if path_str else None

    def get_schema_predicates(self) -> set[tuple[str, int]]:
        """Generates a set of predicates based on the provided schema labels.

        Returns:
            set[tuple[str, int]]: A set of (predicate_name, arity) tuples.
        """
        entities = {(sanitize_atom(label), 1) for label in self.entity_labels}
        relations = {(sanitize_atom(label), 2) for label in self.relation_labels}
        return entities | relations

    def get_kg_predicates_for_rule(
        self,
        rule_set_id: str,
        source_text: str,
        goal_signature: tuple[str, int],
    ) -> set[tuple[str, int]]:
        """Determines which predicates from the KG should be treated as external for a rule set.

        Args:
            rule_set_id (str): The ID of the rule set.
            source_text (str): The raw source code of the Prolog rules.
            goal_signature (tuple[str, int]): The signature of the query goal.

        Returns:
            set[tuple[str, int]]: A set of signatures identified as external KG predicates.
        """
        provenance_path = self.resolve_provenance_path(rule_set_id)

        if provenance_path and provenance_path.is_file():
            try:
                data = json.loads(provenance_path.read_text(encoding="utf-8"))
                return _parse_predicate_signatures(data)
            except (json.JSONDecodeError, OSError) as e:
                logger.error("Failed to read provenance for %s: %s", rule_set_id, e)

        # Fallback: identify predicates called in the rule set that match the schema
        schema_predicates = self.get_schema_predicates()
        defined = collect_head_signatures(source_text)
        body_calls = collect_body_calls(source_text)

        return ((body_calls - defined) & schema_predicates) | (
            {goal_signature} & schema_predicates
        )
