from __future__ import annotations

import json
import math
import re
from typing import Any

from langchain_core.messages import HumanMessage

from ...data_models import PipelineContext
from .prolog_syntax import safe_atom


VARIABLE_NAME = re.compile(r"^[A-Z][A-Za-z0-9_]*$")


def response_text(response: Any) -> str:

    content = getattr(response, "content", response)

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )

    return str(content)


def _validate_plan_argument(argument: dict) -> None:
    if not isinstance(argument, dict) or len(argument) != 1:
        raise ValueError("Each argument must contain exactly one kind.")

    kind, item = next(iter(argument.items()))
    if kind == "var":
        if not isinstance(item, str) or not VARIABLE_NAME.fullmatch(item):
            raise ValueError("Invalid planner variable.")
    elif kind == "atom":
        if not isinstance(item, str) or not item:
            raise ValueError("Invalid planner atom.")
    elif kind == "number":
        if (
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or (isinstance(item, float) and not math.isfinite(item))
        ):
            raise ValueError("Invalid planner number.")
    else:
        raise ValueError(f"Unsupported argument kind: {kind!r}")


def parse_plan_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError("Planner response must be one JSON object.") from exc

    if not isinstance(value, dict):
        raise ValueError("Planner response must be a JSON object.")

    if set(value) != {"predicate", "arguments"}:
        raise ValueError("Planner JSON has unexpected or missing fields.")

    if not isinstance(value["predicate"], str):
        raise ValueError("Planner predicate must be a string.")

    if not isinstance(value["arguments"], list):
        raise ValueError("Planner arguments must be a list.")

    for argument in value["arguments"]:
        _validate_plan_argument(argument)

    return value


# def safe_atom(value: str) -> str:

#     escaped = []

#     for char in value:

#         codepoint = ord(char)

#         if char == "\\":
#             escaped.append("\\\\")

#         elif char == "'":
#             escaped.append("''")

#         elif char == "\n":
#             escaped.append("\\n")

#         elif char == "\r":
#             escaped.append("\\r")

#         elif char == "\t":
#             escaped.append("\\t")

#         elif codepoint < 32 or codepoint == 127:
#             escaped.append(f"\\x{codepoint:x}\\")

#         else:
#             escaped.append(char)

#     return "'" + "".join(escaped) + "'"


def extract_prolog_atoms(*texts: str) -> set[str]:
    combined = "\n".join(texts)
    combined = re.sub(
        r"%[^\n]*|/\*.*?\*/",
        "",
        combined,
        flags=re.DOTALL,
    )

    # Improved regex for quoted atoms
    quoted = set(
        re.findall(
            r"'((?:\\.|[^'\\])*)'",
            combined,
        )
    )

    # Improved regex for bare atoms to be more inclusive of Prolog naming
    # Ensures we don't just get single letters but valid predicate/atom names
    bare = set(
        re.findall(
            r"\b[a-z][A-Za-z0-9_]*\b",
            combined,
        )
    )

    return quoted | bare


class PlanningService:

    def __init__(self, llm: Any):
        self.llm = llm

    async def create_plan(
        self,
        question: str,
        signatures: list[dict[str, Any]],
        graph_facts: str,
        artifacts: list[Any],
        allowed_atoms: set[str],
    ) -> dict[str, Any]:

        prompt = f"""
Choose one Prolog predicate that best answers the question.

Return exactly one JSON object.

Required format:
{{
    "predicate": "predicate_name",
    "arguments": [
        {{"atom": "autopilot"}},
        {{"var": "X"}},
        {{"number": 12}}
    ]
}}

Rules:

- Use only predicates from the supplied signatures.
- The number of arguments must match the signature arity.
- Use lowercase words as atoms, not variables.
- Variables must begin with uppercase letters.
- Use constants only if they occur in graph facts,
  generated facts or selected rules.
- Do not invent facts or constants.
- Return no explanations or Markdown.

Allowed signatures:
{json.dumps(signatures, ensure_ascii=False, indent=2)}

Generated graph facts:
{graph_facts}

Allowed atoms (constants/facts):
{", ".join(sorted(allowed_atoms))}

Selected rules:
{json.dumps(
    [
        {
            "artifact_id": item.artifact_id,
            "domain": item.domain,
        }
        for item in artifacts
    ],
    ensure_ascii=False,
)}

User question:
{question}
""".strip()

        response = await self.llm.ainvoke([HumanMessage(content=prompt)])

        return parse_plan_json(response_text(response))

    def _parse_plan_into_arguments(self, plan: list[str]) -> list[str]:
        """
        A robust parser that attempts to convert LLM "thought" steps
        into valid predicate(arg) strings.
        """
        parsed_goals = []

        # Patterns to catch common LLM "natural language" ways of describing goals
        # 1. "sensor of gps" -> "sensor(gps)"
        # 2. "parameter FS_THR_ENABLE" -> "parameter(FS_THR_ENABLE)"
        # 3. "failsafe_trigger with radio_failsafe" -> "failsafe_trigger(radio_failsafe)"
        # 4. "check communication_link: lost" -> "communication_link(lost)"
        patterns = [
            r"(\w+)\s+of\s+(\w+)",
            r"(\w+)\s+with\s+(\w+)",
            r"(\w+)\s+(?:is|parameter|value|check)\s+(\w+)",
            r"(\w+)\s*[:\-]\s*(\w+)",
            r"(\w+)\s+(\w+)",  # Fallback for "predicate arg"
        ]

        for item in plan:
            cleaned = item.strip().lower()

            # Skip if the item is just a meta-comment or number (e.g., "1.", "Step 1")
            if re.match(r"^\d+[\.\)]", cleaned) or cleaned in [
                "step",
                "plan",
                "predicate",
            ]:
                continue

            # 1. If it's already in predicate(arg) format, use it
            if re.search(r"\w+\(.*\)", cleaned):
                parsed_goals.append(cleaned)
                continue

            # 2. Try linguistic pattern matching
            matched = False
            for pattern in patterns:
                match = re.search(pattern, cleaned)
                if match:
                    parsed_goals.append(f"{match.group(1)}({match.group(2)})")
                    matched = True
                    break

            # 3. If no pattern matches, pass it through (it will fail validation in _render_argument)
            if not matched:
                parsed_goals.append(cleaned)

        return parsed_goals

    def _render_argument(
        self, argument: str, signatures: list[dict], allowed_atoms: set[str]
    ) -> str:
        """
        Renders and validates using dual-layer check:
        Layer 1: Predicate/Arity (against context signatures)
        Layer 2: Atoms (against context allowed atoms)
        """
        match = re.match(r"(\w+)\((.*)\)", argument)
        if not match:
            raise ValueError(
                f"Invalid goal format: {argument!r}. Expected 'predicate(arg)'."
            )

        predicate = match.group(1)
        args_str = match.group(2)
        args = [a.strip() for a in args_str.split(",")] if args_str.strip() else []
        arity = len(args)

        # LAYER 1: Arity Check (via signatures)
        valid_arity = any(
            sig["predicate"] == predicate and sig["arity"] == arity
            for sig in signatures
        )
        if not valid_arity:
            raise ValueError(
                f"Arity mismatch for {predicate!r}: expected valid arity, got {arity}"
            )

        # LAYER 2: Atom Check
        for arg in args:
            # Variables (starting with Uppercase) are allowed and don't need atom check
            if not arg[0].isupper() and arg not in allowed_atoms:
                # DIAGNOSTIC PRINT
                print(f"DEBUG: Validation Failed!")
                print(f"DEBUG: arg: {arg!r} (len: {len(arg)})")
                print(f"DEBUG: arg bytes: {arg.encode('utf-8')}")
                print(f"DEBUG: allowed_atoms sample: {list(allowed_atoms)[:5]}")
                print(
                    f"DEBUG: Is 'radio_failsafe' in allowed_atoms? {'radio_failsafe' in allowed_atoms}"
                )
                raise ValueError(f"Unknown Prolog atom: {arg!r}")

        return f"{predicate}({', '.join(args)})"

    # def make_goal(
    #     self,
    #     plan: dict[str, Any],
    #     context: PipelineContext,
    # ) -> str:

    #     predicate = plan.get("predicate")
    #     arguments = plan.get("arguments")

    #     if not isinstance(predicate, str):
    #         raise ValueError("Invalid predicate.")

    #     if not isinstance(arguments, list):
    #         raise ValueError("Invalid arguments.")

    #     if not re.fullmatch(
    #         r"[a-z][A-Za-z0-9_]*",
    #         predicate,
    #     ):
    #         raise ValueError("Invalid predicate name.")

    #     matching = [
    #         signature
    #         for signature in context.signatures
    #         if (
    #             signature["predicate"] == predicate
    #             and signature["arity"] == len(arguments)
    #         )
    #     ]
    #     if not matching:
    #         raise ValueError(f"No allowed signature for {predicate}/{len(arguments)}.")

    #     allowed_atoms = set(context.graph_atoms)
    #     allowed_atoms.update(extract_prolog_atoms(context.graph_facts))

    #     for artifact in context.rule_files:
    #         source = artifact.prolog_path.read_text(encoding="utf-8")
    #         allowed_atoms.update(extract_prolog_atoms(source))

    #     rendered = [self._render_argument(item, allowed_atoms) for item in arguments]

    #     if not rendered:
    #         return predicate

    #     return f"{predicate}({', '.join(rendered)})"

    # def make_goal(self, plan: Any, context: dict) -> list[str]:
    #     """
    #     Compiles a plan of reasoning steps into a list of Prolog goals.
    #     """
    #     signatures = context.signatures
    #     # We'll need allowed atoms for validation.
    #     # Based on PipelineContext, they are in context.allowed_atoms
    #     allowed_atoms = getattr(context, "allowed_atoms", set())

    #     # Case 1: Plan is a dictionary (from create_plan)
    #     if isinstance(plan, dict):
    #         predicate = plan.get("predicate")
    #         raw_args = plan.get("arguments", [])

    #         if not predicate:
    #             raise ValueError("Planner dictionary missing 'predicate'.")

    #         # Render structured arguments (atoms, vars, numbers)
    #         rendered_args = []
    #         for arg in raw_args:
    #             if isinstance(arg, dict):
    #                 if "atom" in arg:
    #                     rendered_args.append(arg["atom"])
    #                 elif "var" in arg:
    #                     rendered_args.append(arg["var"])
    #                 elif "number" in arg:
    #                     rendered_args.append(str(arg["number"]))
    #                 else:
    #                     raise ValueError(f"Invalid argument structure: {arg}")
    #             else:
    #                 # Fallback for unexpected types
    #                 rendered_args.append(str(arg))

    #         goal_str = f"{predicate}({', '.join(rendered_args)})"

    #         # Validate the constructed goal using the existing logic
    #         # We pass it as a list with one item to reuse the logic
    #         return [self._render_argument(goal_str, signatures, allowed_atoms)]

    #     # Case 2: Plan is a list of strings (natural language plan)
    #     arguments = self._parse_plan_into_arguments(plan)
    #     return [
    #         self._render_argument(item, signatures, allowed_atoms) for item in arguments
    #     ]

    def make_goal(self, plan: Any, context: dict) -> str:
        """
        Compiles a plan of reasoning steps into a single Prolog goal string.
        """
        signatures = context.signatures
        # We'll need allowed atoms for validation.
        # Based on PipelineContext, they are in context.allowed_atoms
        allowed_atoms = getattr(context, "allowed_atoms", set())

        # Case 1: Plan is a dictionary (from create_plan)
        if isinstance(plan, dict):
            predicate = plan.get("predicate")
            raw_args = plan.get("arguments", [])

            if not predicate:
                raise ValueError("Planner dictionary missing 'predicate'.")

            # Render structured arguments (atoms, vars, numbers)
            rendered_args = []
            for arg in raw_args:
                if isinstance(arg, dict):
                    if "atom" in arg:
                        rendered_args.append(arg["atom"])
                    elif "var" in arg:
                        rendered_args.append(arg["var"])
                    elif "number" in arg:
                        rendered_args.append(str(arg["number"]))
                    else:
                        raise ValueError(f"Invalid argument structure: {arg}")
                else:
                    # Fallback for unexpected types
                    rendered_args.append(str(arg))

            goal_str = f"{predicate}({', '.join(rendered_args)})"

            # Validate the constructed goal using the existing logic
            return self._render_argument(goal_str, signatures, allowed_atoms)

        # Case 2: Plan is a list of strings (natural language plan)
        arguments = self._parse_plan_into_arguments(plan)
        if not arguments:
            raise ValueError("No valid goals could be parsed from the plan.")

        # Return the first goal as a string
        return self._render_argument(arguments[0], signatures, allowed_atoms)
