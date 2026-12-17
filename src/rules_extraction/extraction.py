"""
Module for extracting logical rules from source text using LLM chains.
"""

from __future__ import annotations

from typing import cast

import os
import sys
from time import perf_counter
import logging

from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from openai import APIError, LengthFinishReasonError
from pydantic import ValidationError, SecretStr

from ..config import extraction_settings

from .models import (
    DocumentMetadata,
    RuleBatch,
    ExtractionInput,
    MetadataInput,
    InputT,
    OutputT,
)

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
            "(so it covers what functionality is described and what problems are "
            "solved or described) and a short subject domain phrase. Use only the source path "
            "and chunk summaries.",
        ),
        (
            "human",
            "Source path: {source_path}\n\nChunk summaries:\n{summaries}",
        ),
    ]
)


def timed_invoke(
    label: str, chain: Runnable[InputT, OutputT], inputs: InputT
) -> OutputT:
    """Execute a chain invocation with execution time measurement.

    Args:
        label (str): A name of a task.
        chain (Runnable[InputT, OutputT]): An LangChain LLM chain.
        inputs (InputT): Inputs to the LangChain LLM chain prompts.

    Returns
        pydantic.BaseModel: An result of `chain` execution.
    """
    start = perf_counter()
    print(f"Starting {label}", flush=True)
    try:
        res = chain.invoke(inputs)
        return res
    finally:
        print(f"{label} took {perf_counter() - start:.1f}s", flush=True)


def format_validation_error(exception: ValidationError | ValueError) -> str:
    """Format Pydantic ValidationError cleanly.

    Args:
        exception (ValidationError): An exception from Pydantic model validation.

    Returns:
        str: A cleaned validation error that can be passed to LLM.
    """
    if isinstance(exception, ValidationError):
        lines: list[str] = []
        for err in exception.errors():
            loc = ".".join(str(part) for part in err.get("loc", ()))
            msg = err.get("msg", "Validation error")
            bad_val = err.get("input")
            lines.append(f"- {loc}: {msg} (rejected input: {bad_val!r})")
        return "\n".join(lines)[:3000]
    return str(exception)[:3000]


def validate_rule_vocabulary(batch: RuleBatch) -> None:
    """Validate predicate vocabulary and enforce binary rule heads.

    Args:
        batch (RuleBatch): Set of extracted by LLM rules.

    Raises:
        ValueError:
            If rules is not correspond to their form, this exception with explanation is raised.
    """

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
                        f"Rule {rule_index}: predicate {predicate.name!r} "
                        "is not in the configured vocabulary."
                    )

                actual_arity = len(predicate.args)

                if actual_arity != expected_arity:
                    raise ValueError(
                        f"Rule {rule_index}: predicate {predicate.name}/{actual_arity} "
                        f"has the wrong arity; expected /{expected_arity}."
                    )


def invoke_extractor(
    extractor: Runnable[ExtractionInput, RuleBatch],
    source_text: str,
    label: str,
    repair_attempts: int = 3,
) -> RuleBatch:
    """Retry schema or validation failures with feedback.

    Args:
        extractor (Runnable[ExtractionInput, RuleBatch]): 
            An LangChain LLM chain that extracts rules.
        source_text (str): A text from which rules are extracted.
        label (str): A label / name for this rules extraction task.
        repair_attempts (int): How many times LLM chain can be reinvoked to fix validation errors.

    Returns:
         RuleBatch: Set of extracted rules from the provided source text.
    """
    repair_feedback = "None."

    for attempt in range(repair_attempts + 1):
        try:
            result = timed_invoke(
                f"{label} (attempt {attempt + 1})",
                extractor,
                ExtractionInput(
                    source_text=source_text, repair_feedback=repair_feedback
                ),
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
) -> tuple[
    Runnable[ExtractionInput, RuleBatch], Runnable[MetadataInput, DocumentMetadata]
]:
    """Construct LangChain extraction and metadata chains.

    Args:
        base_url (str): A base URL to OpenAI compatable endpoint that is used by LangChain.
        model_name (str): A name / ID of a model that is used for rules extraction.
        max_tokens (int): A maximum number of generated by LLM tokens.

    Returns:
        tuple[Runnable[ExtractionInput, RuleBatch], Runnable[MetadataInput, DocumentMetadata]]:
            1) A rules extraction LLM chain.
            2) Rules metadata extraction LLM chain.
    """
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
        max_tokens=max_tokens,  # type: ignore[call-arg]  # Supported by ChatOpenAI at runtime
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

    extractor = cast(
        Runnable[ExtractionInput, RuleBatch],
        EXTRACTION_PROMPT | structured_extractor,
    )

    structured_metadata = llm.with_structured_output(
        DocumentMetadata,
        method="json_schema",
    ).with_retry(
        retry_if_exception_type=(APIError,),
        wait_exponential_jitter=True,
        stop_after_attempt=3,
        exponential_jitter_params={"initial": 2, "max": 20},
    )

    metadata_chain = cast(
        Runnable[MetadataInput, DocumentMetadata],
        METADATA_PROMPT | structured_metadata,
    )
    return extractor, metadata_chain


def fallback_metadata(source_path: str) -> DocumentMetadata:
    """Provide fallback document metadata if generation fails.

    Args:
        source_path (str): A path to file from which rules must be extracted.

    Returns:
        DocumentMetadata: A fallback rules metadata.
    """
    return DocumentMetadata(
        description=f"Rules extracted from {source_path}.",
        domain="unspecified",
    )
