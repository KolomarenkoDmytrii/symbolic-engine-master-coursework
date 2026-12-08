from __future__ import annotations

from typing import Any

import logging
import multiprocessing
import os
import queue
import re
import tempfile
from pathlib import Path
import json

from pyswip import Prolog

from ..schemas import ReasoningRequest, ProofResponse, ProofAtom, ProofStep

MAX_RETURNED_SOLUTIONS = 10
PROLOG_TIME_LIMIT_SECONDS = 40.0

logger = logging.getLogger(__name__)

_SPAWN = multiprocessing.get_context("spawn")

_DIAGNOSTIC_RULES = r"""
:- use_module(library(http/json)).

kg_external_predicate(_, _) :-
    fail.

kg_external_goal(Goal) :-
    functor(Goal, Name, Arity),
    kg_external_predicate(Name, Arity).

kg_explain(true, _, []) :-
    !.

kg_explain((A, B), Seen, Missing) :-
    !,
    kg_explain(A, Seen, MissingA),
    kg_explain(B, Seen, MissingB),
    append(MissingA, MissingB, Missing).

kg_explain((A ; B), Seen, Missing) :-
    !,
    ( kg_explain(A, Seen, Missing)
    ; kg_explain(B, Seen, Missing)
    ).

kg_explain(Goal, _, []) :-
    kg_external_goal(Goal),
    call(Goal),
    !.

kg_explain(Goal, _, [Goal]) :-
    kg_external_goal(Goal),
    call(Goal),
    !.

kg_explain(Goal, _, []) :-
    predicate_property(Goal, built_in),
    !,
    call(Goal).

kg_explain(Goal, Seen, Missing) :-
    \+ kg_seen_variant(Goal, Seen),
    (   clause(Goal, Body)
    ->  kg_explain(Body, [Goal | Seen], Missing)
    ;   kg_external_goal(Goal) -> Missing = [Goal]
        ; Missing = [Goal] % Treat as missing if it's defined but no clause matches
    ).

kg_seen_variant(Goal, [Seen | _]) :-
    Goal =@= Seen,
    !.
kg_seen_variant(Goal, [_ | Rest]) :-
    kg_seen_variant(Goal, Rest).

kg_json_arg(Arg, "_") :-
    var(Arg),
    !.
kg_json_arg(Arg, Arg) :-
    number(Arg),
    !.
kg_json_arg(Arg, String) :-
    atom(Arg),
    !,
    atom_string(Arg, String).
kg_json_arg(Arg, Arg) :-
    string(Arg),
    !.
kg_json_arg(Arg, String) :-
    term_string(Arg, String).

kg_missing_fact(Goal, Name, Arity, ArgsJson) :-
    kg_explain(Goal, [], Missing),
    member(MissingGoal, Missing),
    functor(MissingGoal, Name, Arity),
    MissingGoal =.. [_ | Args],
    maplist(kg_json_arg, Args, JsonArgs),
    atom_json_term(ArgsJson, JsonArgs, []).
"""


def ensure_sources_have_no_module_declaration(source: str, path: Path) -> None:
    if re.search(r"(?m)^\s*:-\s*module\s*\(", source):
        raise ValueError(f"Module declarations are not supported: {path}")


def _top_level_arity(arguments: str) -> int:
    if not arguments.strip():
        return 0
    depth = 0
    quoted = False
    arity = 1
    for char in arguments:
        if char == "'":
            quoted = not quoted
        elif not quoted:
            if char in "([{":
                depth += 1
            elif char in ")]}":
                depth -= 1
            elif char == "," and depth == 0:
                arity += 1
    return arity


def _collect_body_calls(source: str) -> set[tuple[str, int]]:
    clean = re.sub(r"%[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
    calls: set[tuple[str, int]] = set()
    for clause in re.findall(r"(?s)(.*?\.)(?=\s|$)", clean):
        if ":-" not in clause:
            continue
        body = clause.split(":-", 1)[1]
        for name, args in re.findall(
            r"(?<![A-Za-z0-9_])([a-z][A-Za-z0-9_]*)\s*\(((?:[^()]|\([^()]*\))*)\)",
            body,
        ):
            calls.add((name, _top_level_arity(args)))
    return calls


def _run_in_fresh_engine(
    program_text: str,
    fact_terms: list[str],
    undefined_candidates: list[tuple[str, int]],
    goal: str,
    result_queue: Any,
) -> None:
    program_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".pl", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(program_text)
            program_path = tf.name

        prolog = Prolog()
        prolog.consult(program_path)

        for name, arity in undefined_candidates:
            check = f"functor(H, {name}, {arity}), \\+ predicate_property(H, defined)"
            if list(prolog.query(check, catcherrors=False)):
                prolog.dynamic(f"{name}/{arity}")

        for term in fact_terms:
            prolog.assertz(term)

        solutions = [
            {str(k): str(v) for k, v in solution.items()}
            for solution in prolog.query(
                goal,
                catcherrors=False,
                maxresult=MAX_RETURNED_SOLUTIONS,
            )
        ]

        missing_facts: list[dict[str, Any]] = []

        if not solutions:
            diagnostic_query = f"kg_missing_fact(({goal}), Name, Arity, ArgsJson)"
            seen: set[tuple[str, tuple[Any, ...]]] = set()

            for solution in prolog.query(
                diagnostic_query,
                catcherrors=False,
                maxresult=MAX_RETURNED_SOLUTIONS,
            ):
                predicate = str(solution["Name"])
                args = json.loads(str(solution["ArgsJson"]))
                key = (predicate, tuple(args))

                if key not in seen:
                    seen.add(key)
                    missing_facts.append(
                        {
                            "predicate": predicate,
                            "args": args,
                        }
                    )

        result_queue.put(
            (
                "ok",
                {
                    "solutions": solutions,
                    "missing_facts": missing_facts,
                },
            )
        )
    except Exception as e:
        result_queue.put(("error", str(e)))
    finally:
        if program_path and os.path.exists(program_path):
            os.remove(program_path)


def _collect_head_signatures(source: str) -> set[tuple[str, int]]:
    clean = re.sub(r"%[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
    signatures = set()
    for clause in re.findall(r"(?s)(.*?\.)(?=\s|$)", clean):
        head = clause.split(":-", 1)[0].strip().rstrip(".").strip()
        match = re.fullmatch(r"([a-z][A-Za-z0-9_]*)\s*(?:\((.*)\))?", head, re.DOTALL)
        if match:
            name = match.group(1)
            args = match.group(2) or ""
            signatures.add((name, _top_level_arity(args)))
    return signatures


def _fact_rows(value: Any) -> list[list[Any]]:
    """Normalize facts to rows: [[arg1, arg2], ...]."""
    if not isinstance(value, list):
        return [[value]]

    if not value:
        return []

    if all(isinstance(item, list) for item in value):
        return value

    # Also accept a single flat row, e.g. ["radio_failsafe", "rtl"].
    return [value]


def _parse_predicate_signatures(data: Any) -> set[tuple[str, int]]:
    """Read external predicate signatures from provenance JSON."""
    if not isinstance(data, dict):
        return set()

    entries = data.get("external_predicates")
    if entries is None:
        entries = data.get("kg_predicates", [])

    signatures: set[tuple[str, int]] = set()

    if isinstance(entries, dict):
        # Also accept {"param_value": 2, ...}.
        for name, arity in entries.items():
            if isinstance(arity, int):
                signatures.add((str(name), arity))
        return signatures

    if not isinstance(entries, list):
        return signatures

    for entry in entries:
        if isinstance(entry, str):
            match = re.fullmatch(r"([a-z][A-Za-z0-9_]*)/(\d+)", entry)
            if match:
                signatures.add((match.group(1), int(match.group(2))))
        elif isinstance(entry, dict):
            name = entry.get("name", entry.get("predicate"))
            arity = entry.get("arity")
            if isinstance(name, str) and isinstance(arity, int):
                signatures.add((name, arity))

    return signatures


class PrologService:
    def __init__(
        self,
        rule_index: dict[str, str],
        provenance_index: dict[str, str] | None = None,
        entity_labels: list[str] | tuple[str, ...] = (),
        relation_labels: list[str] | tuple[str, ...] = (),
    ) -> None:
        self.rule_index = rule_index
        self.provenance_index = provenance_index or {}
        self.entity_labels = entity_labels
        self.relation_labels = relation_labels

    def _schema_predicates(self) -> set[tuple[str, int]]:
        """Entity labels are unary; relation labels are binary."""
        return {(self._sanitize_atom(label), 1) for label in self.entity_labels} | {
            (self._sanitize_atom(label), 2) for label in self.relation_labels
        }

    def _resolve_provenance_path(self, rule_set_id: str) -> Path | None:
        normalized = self._normalize_id(rule_set_id)
        path_str = self.provenance_index.get(normalized)
        if not path_str:
            path_str = self.provenance_index.get(rule_set_id)
        return Path(path_str) if path_str else None

    def _kg_predicates_for_rule(
        self,
        rule_set_id: str,
        source: str,
        goal_signature: tuple[str, int],
    ) -> set[tuple[str, int]]:
        provenance_path = self._resolve_provenance_path(rule_set_id)

        if provenance_path and provenance_path.is_file():
            data = json.loads(provenance_path.read_text(encoding="utf-8"))
            # The provenance registry is authoritative for this rule set.
            return _parse_predicate_signatures(data)

        # Fallback when no provenance index/path is configured:
        # use only schema predicates called by this rule set, plus the goal
        # if it is itself a schema predicate.
        schema_predicates = self._schema_predicates()
        defined = _collect_head_signatures(source)
        body_calls = _collect_body_calls(source)
        return ((body_calls - defined) & schema_predicates) | (
            {goal_signature} & schema_predicates
        )

    def _sanitize_atom(self, s: str) -> str:
        return re.sub(r"[^a-z0-9_]", "_", str(s).lower())

    def _normalize_id(self, rule_set_id: str) -> str:
        return Path(rule_set_id).stem if "." in rule_set_id else rule_set_id

    @staticmethod
    def _quote_atom(value: str) -> str:
        escaped = value.replace("\\", "\\\\").replace("'", "\\'")
        return f"'{escaped}'"

    def _format_arg(self, value: Any) -> str:
        """Convert Python value to a valid Prolog term."""
        if value is None:
            return "undefined"

        if isinstance(value, bool):
            return "true" if value else "false"

        # Integers and floats are printed directly
        if isinstance(value, (int, float)):
            return str(value)

        if isinstance(value, str):
            # If it's already a valid Prolog atom (lowercase, alphanumeric), don't quote it
            if re.fullmatch(r"[a-z][a-zA-Z0-9_]*", value):
                return value
            # Otherwise, it must be quoted
            return self._quote_atom(value)

        return self._quote_atom(str(value))

    def _format_term(self, key: str, value: Any) -> str:
        pred = self._sanitize_atom(key)
        if isinstance(value, list):
            args = ", ".join(self._format_arg(v) for v in value)
            return f"{pred}({args})"
        return f"{pred}({self._format_arg(value)})"

    def _resolve_rule_path(self, rule_set_id: str) -> Path | None:
        path_str = self.rule_index.get(self._normalize_id(rule_set_id))
        if not path_str:
            path_str = self.rule_index.get(rule_set_id)
        return Path(path_str) if path_str else None

    def _build_discontiguous_header(self, source: str) -> str:
        clean = re.sub(r"%[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
        indicators: set[str] = set()
        for clause in re.findall(r"(?s)(.*?\.)(?=\s|$)", clean):
            head = clause.split(":-", 1)[0].strip().rstrip(".").strip()
            match = re.fullmatch(
                r"([a-z][A-Za-z0-9_]*)\s*(?:\((.*)\))?", head, re.DOTALL
            )
            if match:
                name = match.group(1)
                args = match.group(2) or ""
                indicators.add(f"{name}/{_top_level_arity(args)}")
        if not indicators:
            return ""
        return ":- discontiguous " + ", ".join(sorted(indicators)) + ".\n"

    def _build_program(
        self,
        rule_path: Path,
        facts: dict[str, Any],
        kg_predicates: set[tuple[str, int]],
    ) -> tuple[str, list[str], list[tuple[str, int]]]:
        source = rule_path.read_text(encoding="utf-8")
        ensure_sources_have_no_module_declaration(source, rule_path)

        fact_terms: list[str] = []
        dynamic_indicators: set[str] = set()

        for key, value in facts.items():
            pred = self._sanitize_atom(key)
            for row in _fact_rows(value):
                if not isinstance(row, list):
                    raise TypeError(f"Fact rows for {key!r} must be lists.")
                dynamic_indicators.add(f"{pred}/{len(row)}")
                args = ", ".join(self._format_arg(arg) for arg in row)
                fact_terms.append(f"{pred}({args})")

        defined = _collect_head_signatures(source)
        body_calls = _collect_body_calls(source)
        candidates = sorted(body_calls - defined)

        # FIX: Instead of limiting external predicates to just the kg_predicates set,
        # we treat every predicate that is called in a body but not defined as a rule
        # head as an external predicate. This ensures the diagnostic logic (kg_explain)
        # can identify them as missing facts.
        external_predicates = set(candidates) | (kg_predicates - defined)

        dynamic_indicators.update(
            f"{name}/{arity}" for name, arity in external_predicates
        )

        dynamic_indicators.add("kg_external_predicate/2")

        header = self._build_discontiguous_header(source)
        if dynamic_indicators:
            header += ":- dynamic " + ", ".join(sorted(dynamic_indicators)) + ".\n"

        external_declarations = "".join(
            f"kg_external_predicate({self._sanitize_atom(name)}, {arity}).\n"
            for name, arity in sorted(external_predicates)
        )

        program_text = (
            header + "\n" + source + "\n" + external_declarations + _DIAGNOSTIC_RULES
        )

        return program_text, fact_terms, candidates

    def _query_in_fresh_engine(
        self,
        program_text: str,
        fact_terms: list[str],
        undefined_candidates: list[tuple[str, int]],
        goal: str,
    ) -> dict[str, Any]:
        spawn_context = multiprocessing.get_context("spawn")
        result_queue = spawn_context.Queue()
        process = spawn_context.Process(
            target=_run_in_fresh_engine,
            args=(program_text, fact_terms, undefined_candidates, goal, result_queue),
            daemon=True,
        )
        process.start()

        try:
            status, payload = result_queue.get(timeout=PROLOG_TIME_LIMIT_SECONDS)
        except queue.Empty:
            process.terminate()
            process.join()
            raise TimeoutError(f"Query exceeded {PROLOG_TIME_LIMIT_SECONDS} seconds.")

        process.join()
        if status == "error":
            raise RuntimeError(payload)
        return payload

    # def execute_reasoning(self, request: ReasoningRequest) -> ProofResponse:
    #     """
    #     Executes reasoning and returns a structured ProofResponse that
    #     distinguishes between proven, not proven, and unknown.
    #     """
    #     rule_path = self._resolve_rule_path(request.rule_set_id)
    #     if rule_path is None:
    #         return ProofResponse(
    #             execution_status="error",
    #             outcome="error",
    #             proved=False,
    #             error=f"Rule set {request.rule_set_id!r} not found.",
    #         )

    #     subj_formatted = self._format_arg(request.goal.subject)
    #     obj_formatted = self._format_arg(request.goal.object)
    #     goal_str = f"{request.goal.predicate}({subj_formatted}, {obj_formatted})"

    #     try:
    #         program_text, fact_terms, candidates = self._build_program(
    #             rule_path, request.facts
    #         )
    #         logger.info("Executing Isolated Query: %s", goal_str)
    #         solutions = self._query_in_fresh_engine(
    #             program_text, fact_terms, candidates, goal_str
    #         )

    #         if solutions:
    #             # Goal proved. return the first solution as result.
    #             return ProofResponse(
    #                 execution_status="ok",
    #                 outcome="proved",
    #                 proved=True,
    #                 # result=solutions[0] or True,
    #                 proof=[],  # Trace not implemented in current pyswip setup
    #             )

    #         # If no solutions, check if some external predicates were missing
    #         provided_signatures = {
    #             (self._sanitize_atom(key), len(value) if isinstance(value, list) else 1)
    #             for key, value in request.facts.items()
    #         }

    #         missing_deps = [
    #             ProofAtom(predicate=name, args=[])
    #             for name, arity in candidates
    #             if (self._sanitize_atom(name), arity) not in provided_signatures
    #         ]

    #         if missing_deps:
    #             return ProofResponse(
    #                 execution_status="ok",
    #                 outcome="unknown",
    #                 proved=False,
    #                 missing_facts=missing_deps,
    #             )

    #         return ProofResponse(
    #             execution_status="ok", outcome="not_proved", proved=False
    #         )

    #     except TimeoutError as e:
    #         return ProofResponse(
    #             execution_status="error", outcome="error", proved=False, error=str(e)
    #         )
    #     except Exception as e:
    #         logger.exception("Reasoning execution failed")
    #         return ProofResponse(
    #             execution_status="error", outcome="error", proved=False, error=str(e)
    #         )

    def execute_reasoning(self, request: ReasoningRequest) -> ProofResponse:
        rule_path = self._resolve_rule_path(request.rule_set_id)
        if rule_path is None:
            return ProofResponse(
                execution_status="error",
                outcome="error",
                proved=False,
                error=f"Rule set {request.rule_set_id!r} not found.",
            )

        predicate = self._sanitize_atom(request.goal.predicate)
        subj_formatted = self._format_arg(request.goal.subject)
        obj_formatted = self._format_arg(request.goal.object)
        goal_str = f"{predicate}({subj_formatted}, {obj_formatted})"

        try:
            source = rule_path.read_text(encoding="utf-8")
            goal_signature = (predicate, 2)
            kg_predicates = self._kg_predicates_for_rule(
                request.rule_set_id,
                source,
                goal_signature,
            )
            logger.info(
                "KG predicates for %s: %s",
                request.rule_set_id,
                sorted(kg_predicates),
            )
            program_text, fact_terms, candidates = self._build_program(
                rule_path,
                request.facts,
                kg_predicates,
            )
            logger.info(
                "====\nGenerated Prolog:\n%s\n====",
                "\n".join(
                    f"{number:03}: {line}"
                    for number, line in enumerate(program_text.splitlines(), start=1)
                ),
            )

            logger.info("Executing isolated query: %s", goal_str)
            result = self._query_in_fresh_engine(
                program_text,
                fact_terms,
                candidates,
                goal_str,
            )

            if result["solutions"]:
                return ProofResponse(
                    execution_status="ok",
                    outcome="proved",
                    proved=True,
                    proof=[],
                    missing_facts=[],
                )

            missing = [
                ProofAtom(
                    predicate=item["predicate"],
                    args=item["args"],
                )
                for item in result["missing_facts"]
            ]

            if missing:
                return ProofResponse(
                    execution_status="ok",
                    outcome="unknown",
                    proved=False,
                    missing_facts=missing,
                )

            return ProofResponse(
                execution_status="ok",
                outcome="not_proved",
                proved=False,
                missing_facts=[],
            )

        except TimeoutError as e:
            return ProofResponse(
                execution_status="error",
                outcome="error",
                proved=False,
                error=str(e),
            )
        except Exception as e:
            logger.exception("Reasoning execution failed")
            return ProofResponse(
                execution_status="error",
                outcome="error",
                proved=False,
                error=str(e),
            )

    def get_predicate_signatures(self, rule_set_id: str) -> dict[str, dict[str, Any]]:
        # (Unchanged from previous version)
        rule_path = self._resolve_rule_path(rule_set_id)
        if rule_path is None:
            return {}
        source = rule_path.read_text(encoding="utf-8")
        clean = re.sub(r"%[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
        signatures: dict[str, dict[str, Any]] = {}
        for clause in re.findall(r"(?s)(.*?\.)(?=\s|$)", clean):
            head = clause.split(":-", 1)[0].strip().rstrip(".").strip()
            match = re.fullmatch(
                r"([a-z][A-Za-z0-9_]*)\s*(?:\((.*)\))?", head, re.DOTALL
            )
            if match:
                name = match.group(1)
                args_raw = match.group(2) or ""
                arity = _top_level_arity(args_raw)
                if name not in signatures:
                    signatures[name] = {"arity": arity, "values": set()}
                for arg in args_raw.split(","):
                    arg = arg.strip()
                    if arg and not arg[0].isupper():
                        signatures[name]["values"].add(arg.strip("'"))
        return {
            name: {"arity": data["arity"], "values": sorted(list(data["values"]))}
            for name, data in signatures.items()
        }
