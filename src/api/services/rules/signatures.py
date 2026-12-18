"""Logic for extracting and merging Prolog rule signatures."""

from __future__ import annotations

import json
import logging
from typing import TypedDict

from .repository import RuleArtifact
from ..prolog.prolog_utils import PredicateArity
from ....rules_extraction.models import PrologRule

logger = logging.getLogger(__name__)


class RuleSignature(TypedDict):
    """Structured definition of a Prolog rule signature.

    Attributes:
        predicate (str): The name of the Prolog predicate.
        args (list[str]): The list of argument values.
        arity (int): The number of arguments.
        artifacts (list[str]): List of artifact IDs contributing to this signature.
        domains (list[str]): List of domains associated with the rule.
        evidence (list[str]): List of evidence strings supporting the rule.
    """

    predicate: str
    args: list[str]
    arity: int
    artifacts: list[str]
    domains: list[str]
    evidence: list[str]


def signature_from_rule(
    rule: PrologRule, artifact_id: str, domain: str
) -> RuleSignature:
    """Constructs a RuleSignature from a PrologRule object.

    Args:
        rule (PrologRule): The PrologRule instance.
        artifact_id (str): The ID of the artifact this rule belongs to.
        domain (str): The domain associated with the artifact.

    Returns:
        RuleSignature: A description of the particular rule signature.
    """
    head = rule.head
    return {
        "predicate": head.name,
        "args": [arg.value for arg in head.args],
        "arity": len(head.args),
        "artifacts": [artifact_id],
        "domains": [domain] if domain else [],
        "evidence": [rule.evidence] if rule.evidence else [],
    }


class SignatureManager:
    """Handles the extraction of signatures from artifacts and their aggregation."""

    def extract_signatures(self, artifact: RuleArtifact) -> list[RuleSignature]:
        """Extracts signatures from a RuleArtifact's provenance file.

        Args:
            artifact (RuleArtifact): The rule artifact containing the path to provenance.

        Returns:
            list[RuleSignature]: A list of extracted rules signatures.
        """
        try:
            if not artifact.provenance_path.exists():
                return []

            raw_data = json.loads(artifact.provenance_path.read_text(encoding="utf-8"))
            rules_data = raw_data.get("rules", [])

            signatures: list[RuleSignature] = []
            for r_dict in rules_data:
                try:
                    rule = PrologRule(**r_dict)
                    signatures.append(
                        signature_from_rule(rule, artifact.artifact_id, artifact.domain)
                    )
                except (TypeError, ValueError) as e:
                    logger.warning(
                        "Failed to extract signature from rule in %s: %s",
                        artifact.artifact_id,
                        e,
                    )
            return signatures

        except (json.JSONDecodeError, OSError) as e:
            logger.error("Error reading signatures for %s: %s", artifact.artifact_id, e)
            return []

    def merge_signature(
        self,
        signature_map: dict[PredicateArity, RuleSignature],
        signature: RuleSignature,
    ) -> None:
        """Merges a signature into the map, aggregating attributes and removing duplicates.

        Args:
            signature_map (dict[PredicateArity, RuleSignature]):
                Map of (predicate, arity) to RuleSignature.
            signature (RuleSignature): The signature to merge.
        """
        key = (signature["predicate"], signature["arity"])
        if key not in signature_map:
            signature_map[key] = signature
            return

        existing = signature_map[key]
        for field in ("artifacts", "domains", "evidence"):
            # Use dict.fromkeys to preserve insertion order while removing duplicates
            existing[field] = list(dict.fromkeys(existing[field] + signature[field]))
