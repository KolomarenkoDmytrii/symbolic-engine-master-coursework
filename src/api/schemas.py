"""Pydantic schemas for API endpoints."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator

from .services.rules.signatures import RuleSignature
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
    args: list[str] = Field(
        description="A list of ground arguments (e.g., ['gps', 'active'])"
    )


class ReasoningRequest(BaseModel):
    """The complete request for the reasoning engine.

    Attributes:
        rule_set_id (str): The ID of the rule set to be used for this reasoning.
        goal (Goal): The logical goal to execute.
        facts (list[FactEntry] | dict[str, Any]): Key-value pairs or structured
            FactEntry objects to inject as facts.
        history (Optional[list[dict[str, str]]]): Previous conversation history.
    """

    rule_set_id: str = Field(
        ..., description="The ID of the rule set to be used for this reasoning."
    )

    goal: Goal = Field(..., description="The logical goal to execute.")
    facts: list[FactEntry] = Field(
        default_factory=list,
        description="Set of predicate name and its args to inject.",
    )
    history: Optional[list[dict[str, str]]] = Field(default_factory=list)


class ProofAtom(BaseModel):
    """A basic logical atom used within a proof.

    Attributes:
        predicate (str): The predicate name of the atom.
        args (list[Any]): The arguments associated with the predicate.
    """

    model_config = ConfigDict(extra="forbid")
    predicate: str = Field(min_length=1)
    args: list[Any]


class ProofStep(BaseModel):
    """A single step in a logical proof.

    Attributes:
        rule (str): The rule applied in this step.
        conclusion (ProofAtom): The logical conclusion reached.
        premises (list[ProofAtom]): The premises used to derive the conclusion.
    """

    model_config = ConfigDict(extra="forbid")
    rule: str = Field(min_length=1)
    conclusion: ProofAtom
    premises: list[ProofAtom] = Field(default_factory=list)


class ProofResponse(BaseModel):
    """The detailed response of a proof execution.

    Attributes:
        execution_status (Literal["ok", "error"]): The status of the engine execution.
        outcome (Literal["proved", "not_proved", "unknown", "error"]): The result of the proof.
        proved (bool): True if the goal was successfully proved.
        proof (list[ProofStep]): The sequence of steps forming the proof.
        missing_facts (list[ProofAtom]): Facts that were missing and prevented a proof.
        error (str | None): Error message if execution failed.
    """

    model_config = ConfigDict(extra="forbid")
    execution_status: Literal["ok", "error"]
    outcome: Literal["proved", "not_proved", "unknown", "error"]
    proved: bool
    proof: list[ProofStep] = Field(default_factory=list)
    missing_facts: list[ProofAtom] = Field(default_factory=list)
    error: str | None = None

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


class ReasoningResponse(BaseModel):
    """The structured result of the reasoning process.

    Attributes:
        status (str): The status of the request.
        result (Optional[Any]): The final result of the reasoning.
        message (Optional[str]): Additional information or error message.
    """

    status: str
    result: Optional[Any] = None
    message: Optional[str] = None


class HistoryMessage(BaseModel):
    """A message in the conversation history.

    Attributes:
        role (Literal["user", "assistant"]): The role of the message sender.
        content (str): The text content of the message.
    """

    role: Literal["user", "assistant"]
    content: str = Field(max_length=12_000)


class QueryRequest(BaseModel):
    """A request to query the system.

    Attributes:
        question (str): The natural language question.
        history (list[HistoryMessage]): The conversation history.
    """

    question: str = Field(min_length=1)
    history: list[HistoryMessage] = Field(default_factory=list)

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


class GraphSearchRequest(BaseModel):
    """A request to search the knowledge graph.

    Attributes:
        query (str): The search query string.
    """

    query: str = Field(min_length=1)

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
        facts (list[dict[str, Any]]): A list of retrieved facts.
    """

    facts: list[dict[str, Any]] = Field(default_factory=list)


class RuleSelectionRequest(BaseModel):
    """A request to select the most relevant rules for a question.

    Attributes:
        question (str): The natural language question.
    """

    question: str = Field(min_length=1)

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


class RuleSelectionResponse(BaseModel):
    """The response containing selected rules and their signatures.

    Attributes:
        selected_rules (list[dict[str, Any]]): The rules selected for the task.
        signatures (list[dict[str, Any]]): The signatures of the selected rules.
    """

    selected_rules: list[dict[str, Any]]
    signatures: list[RuleSignature]


class FactGenerationRequest(BaseModel):
    """A request to generate facts based on a question and current graph state.

    Attributes:
        question (str): The natural language question.
        graph_state (dict[str, Any]): The current state of the knowledge graph.
    """

    question: str = Field(min_length=1)
    graph_state: dict[str, Any]


class PlanRequest(BaseModel):
    """A request to generate a reasoning plan.

    Attributes:
        question (str): The target question.
        signatures (list[dict[str, Any]]): Available rule signatures.
        graph_facts (str): Existing facts in string format.
    """

    question: str
    signatures: list[dict[str, Any]]
    graph_facts: str = ""


class PrologExecutionRequest(BaseModel):
    """A request to execute a raw Prolog goal.

    Attributes:
        goal (str): The Prolog goal string.
    """

    goal: str = Field(min_length=1)


class RuleArtifactResponse(BaseModel):
    """Information about a rule artifact.

    Attributes:
        artifact_id (str): Unique identifier of the artifact.
        domain (str): The domain the artifact belongs to.
        intents (list[str]): The intents covered by this artifact.
        source_path (str): Path to the source file.
    """

    artifact_id: str
    domain: str
    intents: list[str] = Field(default_factory=list)
    source_path: str = ""


class ExecutionResponse(BaseModel):
    """The final response of a full reasoning execution pipeline.

    Attributes:
        question (str): The original question.
        selected_rules (list[str]): The rules used.
        generated_facts (str): Facts generated during the process.
        plan (dict[str, Any]): The execution plan.
        goal (str): The final Prolog goal executed.
        prolog_result (dict[str, Any]): The result from the Prolog engine.
        answer (str | None): The final natural language answer.
    """

    model_config = ConfigDict(from_attributes=True)

    question: str
    selected_rules: list[str]
    generated_facts: str
    plan: dict[str, Any]
    goal: str
    prolog_result: dict[str, Any]
    answer: str | None = None


class GraphExtractionRequest(BaseModel):
    """A request to extract a knowledge graph from text.

    Attributes:
        source_text (str): The input text for extraction.
    """

    source_text: str = Field(
        ...,
        min_length=1,
        description="Input text or query for knowledge graph extraction.",
    )


class GraphExtractionResponse(BaseModel):
    """The response after a graph extraction process.

    Attributes:
        processed (bool): Whether the extraction was successfully processed.
    """

    processed: bool


class RuleExtractionRequest(BaseModel):
    """A request to extract Prolog rules from text.

    Attributes:
        source_text (str): The input text for rule extraction.
        domain (str | None): Optional target domain filter.
    """

    source_text: str = Field(
        ...,
        min_length=1,
        description="Input text or domain specification for Prolog rule extraction.",
    )
    domain: str | None = Field(
        default=None, description="Optional target domain filter."
    )


class RuleExtractionResponse(BaseModel):
    """The response containing extracted rules and their signatures.

    Attributes:
        extracted_rules (list[dict[str, Any]]): The extracted rules.
        signatures (list[Any]): The signatures of the extracted rules.
    """

    extracted_rules: list[FileProcessResult] = Field(default_factory=list)
    signatures: list[Any] = Field(default_factory=list)


class FactBatch(BaseModel):
    """The structured container returned by the LLM for multiple facts.

    Attributes:
        facts (list[FactEntry]): A list of ground facts to generate.
    """

    facts: list[FactEntry] = Field(description="A list of ground facts to generate.")
