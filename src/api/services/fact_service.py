from __future__ import annotations

from typing import Any, Set, Tuple

import json
import logging

from pydantic import BaseModel, Field
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)

from ...data_models import RuleArtifact
from ...config import extraction_settings
from ..schemas import FactEntry, FactBatch
from .prolog_syntax import (
    extract_rule_body_signatures,
    extract_rule_head_signatures,
    safe_atom,
)

logger = logging.getLogger(__name__)

FACT_SYSTEM_PROMPT = """
Extract ground facts from the provided user question and graph state.
Return a structured JSON object containing a list of facts.

Requirements:
1. Use only predicates and arities listed in AVAILABLE_SIGNATURES_BY_CATEGORY.
2. Each fact must contain a predicate string and an args list of strings.
3. All arguments must be ground; do not use variables.
4. Do not invent facts. Use only information explicitly supported by the
   question or graph state.
5. Do not change, round, or otherwise adjust numeric values.
6. Do not infer an event's elapsed duration from a timeout value, an event
   label, or the fact that an event is occurring.
7. Keep thresholds separate from observations. For example, a stated
   timeout of 1 second supports timeout(1); it does not support
   loss_duration(1).
8. Omit facts whose values cannot be determined.
9. Use the exact arity listed for each predicate. In particular, relations
   may have arity 2; follow the supplied signature rather than assuming
   every predicate has arity 1.
10. Represent numeric arguments as strings containing only the number.
    The application must define a consistent unit for each numeric
    predicate argument.

Example:
If an allowed signature is timeout/1 and the user says
"The timeout is 1 second", output timeout("1") only if the application's
unit convention for timeout is seconds.
Do not infer that an event has lasted 1 second.
"""



def construct_prolog_from_json(
    batch: FactBatch,
    allowed_signatures: Set[Tuple[str, int]],
) -> str:
    """
    Converts structured FactBatch into a validated Prolog string.
    """
    checked: list[str] = []

    for entry in batch.facts:
        predicate = entry.predicate
        args = entry.args
        signature = (predicate, len(args))

        # 1. Validate Predicate and Arity
        if signature not in allowed_signatures:
            raise ValueError(f"Predicate or arity not allowed: {predicate}/{len(args)}")

        # 2. Construct the ground fact string safely
        rendered_args = []
        for arg in args:
            # Check if it looks like a number
            import re

            if re.match(r"^-?\d+(\.\d+)?$", arg):
                rendered_args.append(arg)
            else:
                rendered_args.append(safe_atom(arg))

        if rendered_args:
            checked.append(f"{predicate}({', '.join(rendered_args)}).")
        else:
            checked.append(f"{predicate}.")

    return "\n".join(checked)


class FactService:  # pylint: disable=too-few-public-methods

    def __init__(self, llm: Any):
        self.llm = llm
        self.max_retries = 2

    async def generate(
        self,
        question: str,
        graph_state: str,
        artifacts: list[RuleArtifact],
        extra_signatures: list[dict[str, Any]] | None = None,
    ) -> str:
        # 1. Collect Signatures
        allowed_signatures_set: Set[Tuple[str, int]] = set()

        # Categories for the LLM prompt
        signatures_payload: dict[str, list[str]] = {
            "ENTITIES (arity 1)": [],
            "RELATIONS (arity 2)": [],
            "RULE_PREDICATES (various arity)": [],
        }

        # A. Entity Labels (from config)
        for l in extraction_settings.entity_labels:
            signatures_payload["ENTITIES (arity 1)"].append(f"{l}/1")
            allowed_signatures_set.add((l, 1))

        # B. Relation Labels (from config)
        for l in extraction_settings.relation_labels:
            signatures_payload["RELATIONS (arity 2)"].append(f"{l}/2")
            allowed_signatures_set.add((l, 2))

        # C. Rule Predicates (from artifacts)
        for artifact in artifacts:
            try:
                text = artifact.prolog_path.read_text(encoding="utf-8")

                # Head signatures
                for p, a in extract_rule_head_signatures(text):
                    signatures_payload["RULE_PREDICATES (various arity)"].append(
                        f"{p}/{a}"
                    )
                    allowed_signatures_set.add((p, a))

                # Body signatures
                for p, a in extract_rule_body_signatures(text):
                    signatures_payload["RULE_PREDICATES (various arity)"].append(
                        f"{p}/{a}"
                    )
                    allowed_signatures_set.add((p, a))

            except Exception as e:
                logger.error(f"Error scanning rule {artifact.prolog_path}: {e}")

        # D. Extra Signatures (from planning/user)
        if extra_signatures:
            for sig in extra_signatures:
                p = sig.get("predicate")
                a = sig.get("arity")
                if p is not None and a is not None:
                    p_str = str(p)
                    a_int = int(a)
                    allowed_signatures_set.add((p_str, a_int))
                    signatures_payload["RULE_PREDICATES (various arity)"].append(
                        f"{p_str}/{a_int}"
                    )

        # 2. Prepare the Prompt
        structured_llm = self.llm.with_structured_output(FactBatch)

        messages = [
            SystemMessage(content=FACT_SYSTEM_PROMPT),
            HumanMessage(
                content=json.dumps(
                    {
                        "user_question": question,
                        "AVAILABLE_SIGNATURES_BY_CATEGORY": signatures_payload,
                        "graph_state": graph_state,
                        "selected_rules": [a.prolog_path.name for a in artifacts],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            ),
        ]

        # 3. Retry Loop
        for attempt in range(self.max_retries + 1):
            try:
                response = await structured_llm.ainvoke(messages)
                return construct_prolog_from_json(response, allowed_signatures_set)
            except ValueError as e:
                error_msg = str(e)
                logger.warning(
                    f"FactService: Attempt {attempt + 1} failed: {error_msg}"
                )
                if attempt < self.max_retries:
                    messages.append(
                        HumanMessage(
                            content=f"CRITICAL ERROR: {error_msg}. "
                            "Please check the 'AVAILABLE_SIGNATURES_BY_CATEGORY' list. "
                            "Ensure you use the correct predicate and the correct arity. "
                            "Fix it and return the corrected JSON."
                        )
                    )
                else:
                    logger.error(f"FactService: All retries failed. {error_msg}")
                    return ""
            except Exception as e:
                logger.error(f"FactService: Unexpected error: {str(e)}")
                raise e

        return ""
