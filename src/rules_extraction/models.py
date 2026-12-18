"""
Data models for the rules extraction pipeline.

This module defines the structured representation of Prolog-like logical rules,
the input/output contracts for LLM extraction chains, and the metadata
structures used for provenance and pipeline configuration.
"""

from __future__ import annotations

from typing import TypedDict, TypeVar, Literal

import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator
from langchain_core.runnables import Runnable

from ..config import RstSettings

# --- Constants ---
ATOM_RE = re.compile(r"^[a-z][A-Za-z0-9_]*$")
VARIABLE_RE = re.compile(r"^[A-Z_][A-Za-z0-9_]*$")
INTEGER_RE = re.compile(r"^-?\d+$")

# --- The Engine ---


class PrologTerm(BaseModel):
    """A single term in a Prolog predicate, which can be an atom, a variable, or an integer.

    Attributes:
        value (str): The string representation of the term.
        is_variable (bool): Whether the term is a Prolog variable.
    """

    value: str = Field(description="The string representation of the term.")
    is_variable: bool = Field(
        default=False, description="Whether the term is a Prolog variable."
    )

    @model_validator(mode="after")
    def validate_term_format(self) -> "PrologTerm":
        """Validates that the term follows Prolog syntax for atoms, variables, or integers.

        Returns:
            PrologTerm: The validated term with the correct `is_variable` flag.

        Raises:
            ValueError: If the value does not match any expected Prolog term pattern.
        """
        value = self.value

        if INTEGER_RE.fullmatch(value):
            is_variable = False
        elif VARIABLE_RE.fullmatch(value):
            is_variable = True
        elif ATOM_RE.fullmatch(value):
            is_variable = False
        else:
            raise ValueError(
                f"Invalid Prolog term {value!r}: expected an atom, variable, or integer."
            )

        # Derive this rather than trusting a value supplied by the model.
        self.is_variable = is_variable
        return self


class PrologPredicate(BaseModel):
    """A Prolog predicate consisting of a name and a list of terms.

    Attributes:
        name (str): The name of the predicate (must be a lowercase atom).
        args (list[PrologTerm]): The arguments of the predicate.
    """

    name: str = Field(
        description="The name of the predicate (must be a lowercase atom)."
    )
    args: list[PrologTerm] = Field(description="The arguments of the predicate.")

    @model_validator(mode="before")
    @classmethod
    def ensure_args_are_terms(cls, data: object) -> object:
        """Ensures that arguments provided as strings are converted to PrologTerm objects.

        Args:
            data (object): Raw input, which may be any Python object.

        Returns:
            object: Input with string arguments converted when it is a dictionary.
        """
        # Avoid mutating a dictionary owned by the caller.
        if not isinstance(data, dict):
            return data

        data = dict(data)
        args = data.get("args")

        if isinstance(args, list):
            data["args"] = [
                {"value": arg} if isinstance(arg, str) else arg for arg in args
            ]

        return data

    @model_validator(mode="after")
    def validate_predicate_name(self) -> "PrologPredicate":
        """Validates that the predicate name is a valid lowercase Prolog atom.

        Returns:
            PrologPredicate: The validated predicate.

        Raises:
            ValueError: If the name is not a lowercase atom.
        """
        if not ATOM_RE.fullmatch(self.name):
            raise ValueError(
                f"Invalid Prolog predicate name {self.name!r}: "
                "expected a lowercase atom."
            )
        return self


class PrologRuleAlternative(BaseModel):
    """A single alternative (branch) of a Prolog rule's body.

    A rule can have multiple alternatives, which are treated as a logical OR.
    Within an alternative, predicates are treated as a logical AND.

    Attributes:
        predicates (list[PrologPredicate]): The list of predicates in this alternative.
        description (str | None): An optional description of this specific alternative.
    """

    predicates: list[PrologPredicate] = Field(
        default_factory=list, description="The list of predicates in this alternative."
    )
    description: str | None = Field(
        default=None,
        description="An optional description of this specific alternative.",
    )


class PrologRule(BaseModel):
    """A logical rule represented as a Horn clause.

    Consists of a head (consequence) and one or more alternatives (antecedents).
    If no alternatives are provided, the rule is treated as a fact.

    Attributes:
        head (PrologPredicate): The head of the rule.
        alternatives (list[PrologRuleAlternative]): The possible bodies for the rule.
        evidence (str): The source text quotation supporting this rule.
    """

    head: PrologPredicate = Field(description="The head of the rule.")
    alternatives: list[PrologRuleAlternative] = Field(
        description="The possible bodies for the rule."
    )
    evidence: str = Field(description="The source text quotation supporting this rule.")

    @model_validator(mode="after")
    def validate_logic(self) -> "PrologRule":
        """Validates the logical consistency of the rule.

        Checks:
        1. Head does not contain the anonymous variable `_`.
        2. Head variables are bound in every alternative.
        3. Prevents mixing empty alternatives (facts) with non-empty ones.

        Returns:
            PrologRule: The validated rule.

        Raises:
            ValueError: If the rule violates Prolog logical constraints.
        """
        head_vars = {arg.value for arg in self.head.args if arg.is_variable}

        if "_" in head_vars:
            raise ValueError("A head argument cannot be the anonymous variable '_'.")

        if head_vars and not self.alternatives:
            raise ValueError("A rule with head variables must have a body alternative.")

        for index, alternative in enumerate(self.alternatives):
            body_vars = {
                arg.value
                for predicate in alternative.predicates
                for arg in predicate.args
                if arg.is_variable
            }
            missing = head_vars - body_vars

            if missing:
                raise ValueError(
                    f"Alternative {index + 1} does not bind head variables: "
                    f"{sorted(missing)}"
                )

        # An empty body is equivalent to a fact. Avoid ambiguous mixtures
        # of an empty branch and other branches.
        empty_branches = [
            i
            for i, alternative in enumerate(self.alternatives)
            if not alternative.predicates
        ]
        if empty_branches and len(self.alternatives) > 1:
            raise ValueError(
                "An empty alternative makes the whole rule a fact; "
                "remove the other alternatives."
            )

        return self


# --- The API/Pipeline Interface ---


class RuleBatch(BaseModel):
    """The ONLY valid container for extracted rules.

    This model is used as the structured output for the LLM extraction chain.

    Attributes:
        summary (str): A summary of the extracted rules for this batch.
        rules (list[PrologRule]): The list of rules extracted from the text.
    """

    model_config = ConfigDict(extra="forbid")
    summary: str = Field(description="A summary of the extracted rules for this batch.")
    rules: list[PrologRule] = Field(
        description="The list of rules extracted from the text."
    )


class DocumentMetadata(BaseModel):
    """High-level metadata describing the source document.

    Attributes:
        description (str): A detailed description of the document's functionality.
        domain (str): The subject domain of the document.
    """

    description: str = Field(
        description="A detailed description of the document's functionality."
    )
    domain: str = Field(description="The subject domain of the document.")


class ExtractionInput(TypedDict):
    """Inputs for extracting logical rules from source text.

    Attributes:
        source_text (str): The text chunk to analyze.
        repair_feedback (str): Feedback from previous failed validation attempts.
    """

    source_text: str
    repair_feedback: str


class MetadataInput(TypedDict):
    """Inputs for generating metadata from a source path and chunk summaries.

    Attributes:
        source_path (str): The path to the source file.
        summaries (str): A concatenated string of summaries for all chunks.
    """

    source_path: str
    summaries: str


@dataclass
class RulesPipelineConfig:
    """Configuration for the rules extraction pipeline.

    Attributes:
        input_root (Path): Root directory for input documents.
        output_root (Path): Root directory for generated Prolog and provenance files.
        extractor (Runnable[ExtractionInput, RuleBatch]):
            The LangChain LLM chain used for rule extraction.
        metadata_chain (Runnable[MetadataInput, DocumentMetadata]):
            The LangChain LLM chain used for metadata generation.
        rst_settings (RstSettings | None): Specific settings for RST text extraction.
    """

    input_root: Path
    output_root: Path
    extractor: Runnable[ExtractionInput, RuleBatch]
    metadata_chain: Runnable[MetadataInput, DocumentMetadata]
    rst_settings: RstSettings | None = None


@dataclass
class ProvenanceData:
    """Internal data carrier for recording the provenance of extracted rules.

    Attributes:
        output_path (Path): Path to the generated Prolog file.
        source (Path): Path to the original source file.
        relative_path (str): Source path relative to the input root.
        metadata (DocumentMetadata): Generated metadata for the document.
        rules (list[PrologRule]): The final list of deduplicated rules.
        summaries (list[str]): Summaries produced for each chunk.
        chunk_errors (list[ChunkError]): Records of failures during chunk processing.
    """

    output_path: Path
    source: Path
    relative_path: str
    metadata: DocumentMetadata
    rules: list[PrologRule]
    summaries: list[str]
    chunk_errors: list[ChunkError]


@dataclass(frozen=True)
class ProvenanceResult:
    """The result of writing provenance data to disk.

    Attributes:
        provenance_path (Path): Path to the written JSON provenance file.
        status (str): Processing status ('complete', 'partial', or 'failed').
        source_hash (str): SHA256 hash of the source file.
        generated_at (str): ISO timestamp of generation.
    """

    provenance_path: Path
    status: str
    source_hash: str
    generated_at: str


class ChunkError(TypedDict):
    """An extraction error associated with a document chunk.

    Attributes:
        chunk (int): One-based index of the chunk that failed.
        error (str): Error type and message.
    """

    chunk: int
    error: str


class FileProcessResult(TypedDict):
    """Summary of the processing result for a single source file.

    Attributes:
        source_path (str): Relative path to the source file.
        prolog_path (str): Path to the resulting Prolog file.
        provenance_path (str): Path to the resulting provenance file.
        description (str): Description of the document.
        domain (str): Domain of the document.
        status (str): Processing status.
        rule_count (int): Number of rules extracted.
        source_sha256 (str): SHA256 hash of the source file.
        chunk_errors (list[ChunkError]): list of errors encountered per chunk.
        generated_at (str): ISO timestamp of generation.
    """

    source_path: str
    prolog_path: str
    provenance_path: str
    description: str
    domain: str
    status: str
    rule_count: int
    source_sha256: str
    chunk_errors: list[ChunkError]
    generated_at: str


RuleExtractionStatus = Literal["complete", "partial", "failed"]
"""Overall processing status of extraction of a rules set."""


class ProvenanceRecord(BaseModel):
    """JSON-serializable provenance information for an extracted rules artifact.

    Attributes:
        source_path (str): Source document path relative to the input root.
        source_sha256 (str): SHA-256 hash of the source document.
        description (str): Description of the source document.
        domain (str): Subject domain of the source document.
        status (RuleExtractionStatus): Overall processing status.
        rule_count (int): Number of deduplicated rules.
        summaries (list[str]): Summaries produced during extraction.
        chunk_errors (list[ChunkError]): Errors encountered while processing chunks.
        rules (list[dict[str, JsonValue]]): Serialized extracted Prolog rules.
        prolog_path (str): Path to the generated Prolog file.
        generated_at (str): ISO-formatted generation timestamp.
    """

    source_path: str = Field(
        description="Source document path relative to the input root."
    )
    source_sha256: str = Field(description="SHA-256 hash of the source document.")
    description: str = Field(description="Description of the source document.")
    domain: str = Field(description="Subject domain of the source document.")
    status: RuleExtractionStatus = Field(description="Overall processing status.")
    rule_count: int = Field(description="Number of deduplicated rules.")
    summaries: list[str] = Field(description="Summaries produced during extraction.")
    chunk_errors: list[ChunkError] = Field(
        description="Errors encountered while processing chunks."
    )
    rules: list[PrologRule] = Field(description="Serialized extracted Prolog rules.")
    prolog_path: str = Field(description="Path to the generated Prolog file.")
    generated_at: str = Field(description="ISO-formatted generation timestamp.")


InputT = TypeVar("InputT", ExtractionInput, MetadataInput)
OutputT = TypeVar("OutputT", bound=BaseModel)
