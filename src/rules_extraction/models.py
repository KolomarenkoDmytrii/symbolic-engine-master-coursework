from __future__ import annotations

import re
from typing import List, Optional, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

# --- Constants ---
ATOM_RE = re.compile(r"^[a-z][A-Za-z0-9_]*$")
VARIABLE_RE = re.compile(r"^[A-Z_][A-Za-z0-9_]*$")
INTEGER_RE = re.compile(r"^-?\d+$")

# --- The Engine ---


class PrologTerm(BaseModel):
    value: str
    is_variable: bool = False

    @model_validator(mode="after")
    def validate_term_format(self) -> "PrologTerm":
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
    name: str
    args: List[PrologTerm]

    @model_validator(mode="before")
    @classmethod
    def ensure_args_are_terms(cls, data: Any) -> Any:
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
        if not ATOM_RE.fullmatch(self.name):
            raise ValueError(
                f"Invalid Prolog predicate name {self.name!r}: "
                "expected a lowercase atom."
            )
        return self


class PrologRuleAlternative(BaseModel):
    predicates: List[PrologPredicate] = Field(default_factory=list)
    description: Optional[str] = None


class PrologRule(BaseModel):
    head: PrologPredicate
    alternatives: List[PrologRuleAlternative]
    evidence: str

    @model_validator(mode="after")
    def validate_logic(self) -> "PrologRule":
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
    """The ONLY valid container for extracted rules."""

    model_config = ConfigDict(extra="forbid")
    summary: str
    rules: List[PrologRule]


class DocumentMetadata(BaseModel):
    description: str
    domain: str


class RuleIR(BaseModel):
    rule_name: str
    head: str
    body: List[Any]
    raw_source_text: str
