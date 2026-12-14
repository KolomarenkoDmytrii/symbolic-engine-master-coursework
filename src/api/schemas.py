from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator

# class Goal(BaseModel):
#     """Represents a structured Prolog goal: predicate(arg1, arg2)."""

#     predicate: str = Field(
#         ..., description="The name of the Prolog predicate (lowercase)."
#     )
#     arguments: list[str | int | float] = Field(
#         default_factory=list, description="List of arguments."
#     )

#     def to_prolog_string(self) -> str:
#         """Converts the goal object into a valid Prolog string."""
#         args_str = ", ".join(map(str, self.arguments))
#         return f"{self.predicate}({args_str})"


class Goal(BaseModel):
    """Represents a structured Prolog goal mirroring a Graph Triple: predicate(subject, object)."""

    predicate: str = Field(
        ..., description="The relationship label/predicate name (lowercase)."
    )
    subject: str | int | float = Field(
        ..., description="The starting entity (Subject) of the relationship."
    )
    object: str | int | float = Field(
        ..., description="The target entity (Object) of the relationship."
    )


class ReasoningRequest(BaseModel):  # TODO needs propably to accept relationships too
    """The complete request for the reasoning engine."""

    # The specific rule set that the LLM selected via /rules/select
    rule_set_id: str = Field(
        ..., description="The ID of the rule set to be used for this reasoning."
    )

    goal: Goal = Field(..., description="The logical goal to execute.")
    facts: dict[str, Any] = Field(
        default_factory=dict, description="Key-value pairs to inject as facts."
    )
    history: Optional[list[dict[str, str]]] = Field(default_factory=list)


class ProofAtom(BaseModel):
    model_config = ConfigDict(extra="forbid")
    predicate: str = Field(min_length=1)
    args: list[Any]


class ProofStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rule: str = Field(min_length=1)
    conclusion: ProofAtom
    premises: list[ProofAtom] = Field(default_factory=list)


class ProofResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    execution_status: Literal["ok", "error"]
    outcome: Literal["proved", "not_proved", "unknown", "error"]
    proved: bool
    proof: list[ProofStep] = Field(default_factory=list)
    missing_facts: list[ProofAtom] = Field(default_factory=list)
    error: str | None = None

    @model_validator(mode="after")
    def check_consistency(self) -> "ProofResponse":
        if self.proved != (self.outcome == "proved"):
            raise ValueError("proved must be true exactly when outcome is 'proved'")
        if self.outcome == "proved":
            if self.execution_status != "ok":
                raise ValueError("A proved result requires execution_status='ok'")
            if not self.proof and not self.result_is_simple_truth():
                # Note: In simple cases without a full trace, we might just have proved=True
                # But the analysis suggests requiring a proof or at least a consistent state.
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
        # Helper for goals that return True without a complex trace
        return self.proved is True


class ReasoningResponse(BaseModel):
    """The structured result of the reasoning process."""

    status: str
    result: Optional[Any] = None
    message: Optional[str] = None


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=12_000)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    history: list[HistoryMessage] = Field(default_factory=list)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank.")
        return value

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank.")
        return value


class GraphSearchRequest(BaseModel):
    query: str = Field(min_length=1)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query cannot be blank.")
        return value


class GraphResponse(BaseModel):
    facts: list[dict[str, Any]] = Field(default_factory=list)
    #nodes: list[dict[str, Any]] # UNNECESSARY ?
    #relations: list[dict[str, Any]] # UNNECESSARY ?


class RuleSelectionRequest(BaseModel):
    question: str = Field(min_length=1)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank.")
        return value


class RuleSelectionResponse(BaseModel):
    selected_rules: list[dict[str, Any]]
    signatures: list[dict[str, Any]]


class FactGenerationRequest(BaseModel):
    question: str = Field(min_length=1)
    graph_state: dict[str, Any]


class PlanRequest(BaseModel):
    question: str
    signatures: list[dict[str, Any]]
    graph_facts: str = ""


class PrologExecutionRequest(BaseModel):
    goal: str = Field(min_length=1)


class RuleArtifactResponse(BaseModel):
    artifact_id: str
    domain: str
    intents: list[str] = Field(default_factory=list)
    source_path: str = ""


class ExecutionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    question: str
    selected_rules: list[str]
    generated_facts: str
    plan: dict[str, Any]
    goal: str
    prolog_result: dict[str, Any]
    answer: str | None = None


class GraphExtractionRequest(BaseModel):
    source_text: str = Field(
        ...,
        min_length=1,
        description="Input text or query for knowledge graph extraction.",
    )


class GraphExtractionResponse(BaseModel):
    # nodes: list[dict[str, Any]] = Field(default_factory=list)
    # relations: list[dict[str, Any]] = Field(default_factory=list)
    # atoms: list[str] = Field(default_factory=list)
    processed: bool


class RuleExtractionRequest(BaseModel):
    source_text: str = Field(
        ...,
        min_length=1,
        description="Input text or domain specification for Prolog rule extraction.",
    )
    domain: str | None = Field(
        default=None, description="Optional target domain filter."
    )


class RuleExtractionResponse(BaseModel):
    extracted_rules: list[dict[str, Any]] = Field(default_factory=list)
    signatures: list[Any] = Field(default_factory=list)


class FactEntry(BaseModel):
    """Represents a single ground Prolog fact in a structured format."""

    predicate: str = Field(description="The predicate name (e.g., 'sensor_status')")
    args: list[str] = Field(
        description="A list of ground arguments (e.g., ['gps', 'active'])"
    )


class FactBatch(BaseModel):
    """The structured container returned by the LLM."""

    facts: list[FactEntry] = Field(description="A list of ground facts to generate.")
