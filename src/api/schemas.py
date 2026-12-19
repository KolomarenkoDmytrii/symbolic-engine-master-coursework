"""Pydantic schemas for API endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator

from .services.rules.signatures import RuleSignature
from .services.prolog.prolog_utils import PrologArg
from ..rules_extraction.models import FileProcessResult


class Goal(BaseModel):
    """Represents a structured Prolog goal mirroring a Graph Triple: predicate(subject, object).

    Attributes:
        predicate (str): The relationship label/predicate name (lowercase).
        subject (str | int | float): The starting entity (Subject) of the relationship.
        object (str | int | float): The target entity (Object) of the relationship.
    """

    predicate: str = Field(
        ..., description="The relationship label/predicate name (lowercase)."
    )
    subject: str | int | float = Field(
        ..., description="The starting entity (Subject) of the relationship."
    )
    object: str | int | float = Field(
        ..., description="The target entity (Object) of the relationship."
    )


class FactEntry(BaseModel):
    """Represents a single ground Prolog fact in a structured format.

    Attributes:
        predicate (str): The predicate name (e.g., 'sensor_status').
        args (list[str]): A list of ground arguments (e.g., ['gps', 'active']).
    """

    predicate: str = Field(description="The predicate name (e.g., 'sensor_status')")
    args: list[PrologArg] = Field(
        description="A list of ground arguments (e.g., ['gps', 'active'])"
    )


class ReasoningRequest(BaseModel):
    """The complete request for the reasoning engine.

    Attributes:
        rule_set_id (str): The ID of the rule set to be used for this reasoning.
        goal (Goal): The logical goal to execute.
        facts (list[FactEntry]): Key-value pairs or structured
            FactEntry objects to inject as facts.
    """

    rule_set_id: str = Field(
        ..., description="The ID of the rule set to be used for this reasoning."
    )

    goal: Goal = Field(..., description="The logical goal to execute.")
    facts: list[FactEntry] = Field(
        default_factory=list,
        description="Key-value pairs or structured `FactEntry` objects to inject as facts.",
    )


class ProofAtom(BaseModel):
    """A basic logical atom used within a proof.

    Attributes:
        predicate (str): The predicate name of the atom.
        args (list[PrologArg]): The arguments associated with the predicate.
    """

    model_config = ConfigDict(extra="forbid")
    predicate: str = Field(min_length=1, description="The predicate name of the atom.")
    args: list[PrologArg] = Field(
        description="The arguments associated with the predicate."
    )


class ProofStep(BaseModel):
    """A single step in a logical proof.

    Attributes:
        rule (str): The rule applied in this step.
        conclusion (ProofAtom): The logical conclusion reached.
        premises (list[ProofAtom]): The premises used to derive the conclusion.
    """

    model_config = ConfigDict(extra="forbid")
    rule: str = Field(min_length=1, description="The rule applied in this step.")
    conclusion: ProofAtom = Field(description="The logical conclusion reached.")
    premises: list[ProofAtom] = Field(
        default_factory=list, description="The premises used to derive the conclusion."
    )


class ProofResponse(BaseModel):
    """The detailed response of a proof execution.

    Attributes:
        execution_status (Literal["ok", "error"]): The status of the engine execution.
        outcome (Literal["proved", "not_proved", "unknown", "error"]): The result of the proof.
        proved (bool): `True` if the goal was successfully proved.
        proof (list[ProofStep]): The sequence of steps forming the proof.
        missing_facts (list[ProofAtom]): Facts that were missing and prevented a proof.
        error (str | None): Error message if execution failed.
    """

    model_config = ConfigDict(extra="forbid")
    execution_status: Literal["ok", "error"] = Field(
        description="The status of the engine execution."
    )
    outcome: Literal["proved", "not_proved", "unknown", "error"] = Field(
        description="The result of the proof."
    )
    proved: bool = Field(description="`True` if the goal was successfully proved.")
    proof: list[ProofStep] = Field(
        default_factory=list, description="The sequence of steps forming the proof."
    )
    missing_facts: list[ProofAtom] = Field(
        default_factory=list,
        description="Facts that were missing and prevented a proof.",
    )
    error: str | None = Field(
        default=None, description="Error message if execution failed."
    )

    @model_validator(mode="after")
    def check_consistency(self) -> "ProofResponse":
        """Validates the consistency of the proof outcome and status.

        Returns:
            ProofResponse: The validated response object.

        Raises:
            ValueError: If the outcome, status, or proof steps are inconsistent.
        """
        if self.proved != (self.outcome == "proved"):
            raise ValueError("proved must be true exactly when outcome is 'proved'")
        if self.outcome == "proved":
            if self.execution_status != "ok":
                raise ValueError("A proved result requires execution_status='ok'")
            if not self.proof and not self.result_is_simple_truth():
                pass
            if self.missing_facts:
                raise ValueError("A proved result cannot have missing_facts")
        elif self.outcome == "unknown":
            if not self.missing_facts:
                raise ValueError("'unknown' must identify missing_facts")
        elif self.outcome == "error":
            if self.execution_status != "error":
                raise ValueError("'error' requires execution_status='error'")
        return self

    def result_is_simple_truth(self) -> bool:
        """Helper to determine if the result is a simple boolean truth.

        Returns:
            bool: True if the result is simple truth, False otherwise.
        """
        return self.proved is True


class GraphSearchRequest(BaseModel):
    """A request to search the knowledge graph.

    Attributes:
        query (str): The search query string.
    """

    query: str = Field(min_length=1, description="The search query string.")

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        """Ensures the query is not empty or whitespace.

        Args:
            value (str): The query text to validate.

        Returns:
            str: The trimmed query text.

        Raises:
            ValueError: If the query is blank.
        """
        value = value.strip()
        if not value:
            raise ValueError("Query cannot be blank.")
        return value


class GraphResponse(BaseModel):
    """The response containing facts retrieved from the knowledge graph.

    Attributes:
        facts (list[FactEntry]): A list of retrieved facts.
    """

    facts: list[FactEntry] = Field(
        default_factory=list, description="A list of retrieved facts."
    )


class RuleSelectionRequest(BaseModel):
    """A request to select the most relevant rules for a question.

    Attributes:
        question (str): The natural language question.
    """

    question: str = Field(min_length=1, description="The natural language question.")

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        """Ensures the question is not empty or whitespace.

        Args:
            value (str): The question text to validate.

        Returns:
            str: The trimmed question text.

        Raises:
            ValueError: If the question is blank.
        """
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank.")
        return value


class SelectedRule(BaseModel):
    """Represents a rule selected for a specific task.

    Attributes:
        artifact_id (str): The identifier of the artifact containing the rule.
        domain (str): The domain the rule belongs to.
    """

    artifact_id: str = Field(
        ..., description="The identifier of the artifact containing the rule."
    )
    domain: str = Field(..., description="The domain the rule belongs to.")


class RuleSelectionResponse(BaseModel):
    """The response containing selected rules and their signatures.

    Attributes:
        selected_rules (list[SelectedRule]): The rules selected for the task.
        signatures (list[RuleSignature]): The signatures of the selected rules.
    """

    selected_rules: list[SelectedRule] = Field(
        description="The rules selected for the task."
    )
    signatures: list[RuleSignature] = Field(
        description="The signatures of the selected rules."
    )


# class GraphExtractionRequest(BaseModel):
#     """A request to extract a knowledge graph from text.

#     Attributes:
#         source_text (str): The input text for knowledge graph extraction.
#     """

#     source_text: str = Field(
#         ...,
#         min_length=1,
#         description="Input text or query for knowledge graph extraction.",
#     )


class GraphExtractionResponse(BaseModel):
    """The response after a graph extraction process.

    Attributes:
        processed (bool): Whether the extraction was successfully processed.
    """

    processed: bool = Field(
        description="Whether the extraction was successfully processed."
    )


# class RuleExtractionRequest(BaseModel):
#     """A request to extract Prolog rules from text.

#     Attributes:
#         source_text (str): The input text for rule extraction.
#         domain (str | None): Optional target domain filter.
#     """

#     source_text: str = Field(
#         ...,
#         min_length=1,
#         description="Input text or domain specification for Prolog rule extraction.",
#     )
#     domain: str | None = Field(
#         default=None, description="Optional target domain filter."
#     )


class RuleExtractionResponse(BaseModel):
    """The response containing extracted rules and their signatures.

    Attributes:
        extracted_rules (list[FileProcessResult]): The extracted rules.
        signatures (list[RuleSignature]): The signatures of the extracted rules.
    """

    extracted_rules: list[FileProcessResult] = Field(
        default_factory=list, description="The extracted rules."
    )
    signatures: list[RuleSignature] = Field(
        default_factory=list, description="The signatures of the extracted rules."
    )


class ServiceStatuses(BaseModel):
    """Statuses of the core services.

    Attributes:
        graph (Literal["initialized", "missing"]): Graph service status.
        rules (Literal["initialized", "missing"]): Rules service status.
        query (Literal["initialized", "missing"]): Query service status.
    """

    graph: Literal["initialized", "missing"] = Field(
        description="Graph service status."
    )
    rules: Literal["initialized", "missing"] = Field(
        description="Rules service status."
    )
    query: Literal["initialized", "missing"] = Field(
        description="Query service status."
    )


class HealthResponse(BaseModel):
    """Successful health-check response.

    Attributes:
        status (Literal["ok"]): Overall health status.
        services (ServiceStatuses): Status of each core service.
    """

    status: Literal["ok"] = Field(description="Overall health status.")
    services: ServiceStatuses = Field(
        description="Initialization status of core services."
    )


class UnhealthyHealthResponse(BaseModel):
    """Unhealthy health-check response.

    Attributes:
        status (Literal["unhealthy"]): Overall health status.
        detail (str): Explanation of the unhealthy status.
    """

    status: Literal["unhealthy"] = Field(description="Overall health status.")
    detail: str = Field(description="Brief explanation of the failure.")
