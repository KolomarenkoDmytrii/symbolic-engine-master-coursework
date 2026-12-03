from __future__ import annotations

from typing import Any

import os
import sys
from time import perf_counter
from pathlib import Path
import logging

from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from openai import APIError, LengthFinishReasonError
from pydantic import ValidationError, SecretStr

from ..config import extraction_settings

# CLEANED: Only import what is actually used in the new engine
from .models import DocumentMetadata, RuleBatch, RuleIR
from .compilation import atomic_write_json, atomic_write_text, render_prolog

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = f"""
Task: Extract Logical Rules from Source Text

Extract only general logical rules that are explicitly supported by the supplied source text.
Translate statements in the source into structured Horn-clause rules. 

## 1. Source-grounding requirements
- Use only information explicitly stated or logically entailed by the source text.
- Do not invent conditions, consequences, or relationships.


## 2. JSON Structure (Semantic Guidance)

The output must follow the schema provided by the system. Ensure:
- **Head**: Contains a `name` (string) and `args` (list of exactly TWO strings).
- **Alternatives**: A list of lists. Each inner list is a conjunction (AND) of predicates.
- **Predicates**: Each predicate object must have a `name` and `args`.
- **Evidence**: A short, exact quotation supporting the rule.
- Follow the supplied JSON schema exactly. Predicate arguments are PrologTerm
  values; do not put a variable name in the predicate's name field.
- Predicate names must be lowercase names from the listed vocabulary.
- Use only the configured arity for body predicates.
- EVERY rule head MUST be binary (arity 2).
- Unary predicates MUST NEVER appear in rule heads.
- Unary predicates MAY appear in rule bodies when appropriate.
- Do not invent additional arguments or relationships merely to satisfy the
  binary-head requirement.
- If a source statement cannot be represented using an available binary
  predicate as its head without inventing information, do not extract it.
- Every variable in the head must occur in the body of every alternative.
- Do not output operators, parentheses, or complete Prolog text as term values.

## 3. Variable & Atom Convention

- **Variables**: Use Uppercase or Underscore (e.g., `X`, `FlightMode`, `_Temp`).
- **Atoms**: Use lowercase snake_case (e.g., `land`, `rtl`, `low_voltage`).
- **Head-Variable Binding**: Every variable introduced in the `head` MUST
  appear in every `alternative` in the `alternatives` list.

## 4. Predicate Vocabulary

Use ONLY the following predicates:

### Rule heads (arity 2 ONLY):
{", ".join(f"{p}/2" for p in extraction_settings.relation_labels)}
- `param_value/2`

### Rule body predicates:

Unary entity predicates (arity 1):
{", ".join(f"{p}/1" for p in extraction_settings.entity_labels)}.

Binary relation predicates (arity 2):
{", ".join(f"{p}/2" for p in extraction_settings.relation_labels)}.

Configuration predicate:
- `param_value/2`: first argument is the parameter name;
  second is the value.

IMPORTANT:
- Rule heads MUST use predicates from the binary rule-head vocabulary.
- Entity predicates with arity 1 are BODY-ONLY.
- Never use an entity predicate as a rule head.
"""

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
        ("human", "Source text:\n\n{source_text}"),
        (
            "human",
            "Validation feedback from a previous attempt, if any:\n"
            "{repair_feedback}",
        ),
    ]
)

METADATA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Write a specific and descriptive 4-6 sentences description "
            "(so it covers what functionality is described and what problems are solved or described) "
            "and a short subject domain phrase. Use only the source path and chunk summaries.",
        ),
        (
            "human",
            "Source path: {source_path}\n\nChunk summaries:\n{summaries}",
        ),
    ]
)


def timed_invoke(label: str, chain: Any, inputs: dict[str, Any]) -> Any:
    """Execute a chain invocation with execution time measurement."""
    start = perf_counter()
    print(f"Starting {label}", flush=True)
    try:
        res = chain.invoke(inputs)
        return res
    finally:
        print(f"{label} took {perf_counter() - start:.1f}s", flush=True)


def format_validation_error(exc: Exception) -> str:
    """Format Pydantic ValidationError cleanly."""
    if isinstance(exc, ValidationError):
        lines: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ()))
            msg = err.get("msg", "Validation error")
            bad_val = err.get("input")
            lines.append(f"- {loc}: {msg} (rejected input: {bad_val!r})")
        return "\n".join(lines)[:3000]
    return str(exc)[:3000]


def validate_rule_vocabulary(batch: RuleBatch) -> None:
    """Validate predicate vocabulary and enforce binary rule heads."""

    body_allowed: dict[str, int] = {}

    for name in extraction_settings.entity_labels:
        body_allowed[name] = 1

    for name in extraction_settings.relation_labels:
        if name in body_allowed and body_allowed[name] != 2:
            raise ValueError(
                f"Predicate {name!r} is configured with conflicting arities."
            )
        body_allowed[name] = 2

    if "param_value" in body_allowed and body_allowed["param_value"] != 2:
        raise ValueError(
            "Predicate 'param_value' conflicts with the configured vocabulary."
        )

    body_allowed["param_value"] = 2

    # Only binary predicates can appear in rule heads.
    head_allowed = {name for name, arity in body_allowed.items() if arity == 2}

    for rule_index, rule in enumerate(batch.rules, start=1):

        # Validate rule head separately.
        head = rule.head

        if head.name not in head_allowed:
            raise ValueError(
                f"Rule {rule_index}: predicate {head.name!r} "
                "is not allowed in a rule head. "
                "Rule heads must use binary predicates."
            )

        if len(head.args) != 2:
            raise ValueError(
                f"Rule {rule_index}: head predicate "
                f"{head.name}/{len(head.args)} has the wrong arity; "
                "expected /2."
            )

        # Validate body predicates using the original vocabulary.
        for alternative in rule.alternatives:
            for predicate in alternative.predicates:

                expected_arity = body_allowed.get(predicate.name)

                if expected_arity is None:
                    raise ValueError(
                        f"Rule {rule_index}: predicate {predicate.name!r} is not in the configured vocabulary."
                    )

                actual_arity = len(predicate.args)

                if actual_arity != expected_arity:
                    raise ValueError(
                        f"Rule {rule_index}: predicate {predicate.name}/{actual_arity} has the wrong arity; "
                        f"expected /{expected_arity}."
                    )


def invoke_extractor(
    extractor: Any,
    source_text: str,
    label: str,
    repair_attempts: int = 3,
) -> RuleBatch:
    """Retry schema or validation failures with feedback."""
    repair_feedback = "None."

    for attempt in range(repair_attempts + 1):
        try:
            result = timed_invoke(
                f"{label} (attempt {attempt + 1})",
                extractor,
                {
                    "source_text": source_text,
                    "repair_feedback": repair_feedback,
                },
            )
            if not isinstance(result, RuleBatch):
                raise TypeError(f"Expected RuleBatch, got {type(result).__name__}.")
            validate_rule_vocabulary(result)
            return result

        except LengthFinishReasonError as exc:
            completion = exc.completion
            choice = completion.choices[0]
            logger.error("finish_reason=%s", choice.finish_reason)
            logger.error("partial_content=%r", (choice.message.content or "")[:60000])
            print(f"Length limit reached for {label}: {exc}", file=sys.stderr)
            raise

        except (ValidationError, OutputParserException, ValueError) as exc:
            if attempt >= repair_attempts:
                raise

            formatted_errors = format_validation_error(exc)
            repair_feedback = (
                "The previous structured response failed validation. "
                "Fix ONLY the listed errors and return the full batch again:\n"
                f"{formatted_errors}\n\n"
                "REPAIR INSTRUCTIONS:\n"
                "1. Ensure all head variables appear in every alternative.\n"
                "2. Use only lowercase_snake_case for atoms.\n"
                "3. Use uppercase for variables.\n"
                "4. Every rule head MUST have exactly two arguments.\n"
                "5. Rule heads MUST use binary predicates only.\n"
                "6. Unary entity predicates are allowed ONLY in rule bodies.\n"
                "7. Check body predicate arities against the configured vocabulary."
            )

    raise RuntimeError("Extractor retry loop exited unexpectedly.")


def build_chains(
    base_url: str,
    model_name: str,
    max_tokens: int = 40960,  # 20480
) -> tuple[Any, Any]:
    """Construct LangChain extraction and metadata chains."""
    api_key = SecretStr(
        os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY") or "local-endpoint"
    )

    llm = ChatOpenAI(
        base_url=base_url,
        api_key=api_key,
        model=model_name,
        temperature=0,  # 0
        timeout=720,
        max_retries=3,
        max_tokens=max_tokens,
        # streaming=True,
    )

    # The extractor uses RuleBatch (which contains Rule objects via the Bridge)
    structured_extractor = llm.with_structured_output(
        RuleBatch,
        method="json_schema",
    ).with_retry(
        retry_if_exception_type=(APIError,),
        wait_exponential_jitter=True,
        stop_after_attempt=3,
        exponential_jitter_params={"initial": 2, "max": 20},
    )

    extractor = EXTRACTION_PROMPT | structured_extractor

    structured_metadata = llm.with_structured_output(
        DocumentMetadata,
        method="json_schema",
    ).with_retry(
        retry_if_exception_type=(APIError,),
        wait_exponential_jitter=True,
        stop_after_attempt=3,
        exponential_jitter_params={"initial": 2, "max": 20},
    )

    metadata_chain = METADATA_PROMPT | structured_metadata
    return extractor, metadata_chain


# def extract_rules_from_docs(docs_dir: Path, settings: Any) -> list[str]:
#     all_compiled_rules: list[str] = []
#     doc_files = sorted(docs_dir.glob("**/*.rst"))


#     for doc_path in doc_files:
#         text = doc_path.read_text(encoding="utf-8")
#         try:
#             batch = invoke_extractor(settings.extractor, text, f"doc:{doc_path.name}")
#             # Now batch.rules contains PrologRule objects directly
#             for rule in batch.rules:
#                 compiled_clause = render_prolog([rule])
#                 all_compiled_rules.append(compiled_clause.strip())
#         except Exception as e:
#             logger.error(f"Failed: {e}")
#     return all_compiled_rules
def extract_rules_from_docs(docs_dir: Path, settings: Any) -> list[str]:
    """Extracts rules and groups them by predicate to avoid Prolog discontiguous warnings."""
    # Use a dictionary to group rules by their head predicate name
    grouped_rules = defaultdict(list)
    doc_files = sorted(docs_dir.glob("**/*.rst"))

    for doc_path in doc_files:
        text = doc_path.read_text(encoding="utf-8")
        try:
            batch = invoke_extractor(settings.extractor, text, f"doc:{doc_path.name}")
            for rule in batch.rules:
                # Group by the head predicate name
                head_name = rule.head.name
                grouped_rules[head_name].append(rule)
        except Exception as e:
            logger.error(f"Failed: {e}")

    # Now flatten the grouped rules into a list of compiled Prolog strings
    all_compiled_rules: list[str] = []
    for predicate_name in sorted(grouped_rules.keys()):
        rules_for_pred = grouped_rules[predicate_name]
        # Render all rules for this predicate together
        compiled_clause = render_prolog(rules_for_pred)
        all_compiled_rules.append(compiled_clause.strip())

    return all_compiled_rules


def fallback_metadata(source_path: str) -> DocumentMetadata:
    """Provide fallback document metadata if generation fails."""
    return DocumentMetadata(
        description=f"Rules extracted from {source_path}.",
        domain="unspecified",
    )
