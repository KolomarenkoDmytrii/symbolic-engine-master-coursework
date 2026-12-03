from __future__ import annotations

import logging
import multiprocessing
import os
import queue
import re
import tempfile
from pathlib import Path
from typing import Any

from pyswip import Prolog

from ..schemas import ReasoningRequest, ReasoningResponse

MAX_RETURNED_SOLUTIONS = 10
PROLOG_TIME_LIMIT_SECONDS = 40.0

logger = logging.getLogger(__name__)

# "spawn" starts a brand-new interpreter, so each child imports pyswip and
# creates its own Prolog engine. Forked children would inherit the parent's
# already-loaded global database, which defeats the isolation.
_SPAWN = multiprocessing.get_context("spawn")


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
    """Returns (name, arity) for every predicate called in a rule body."""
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
    """
    Runs in a child process. Creates a new pyswip engine, loads the rule file,
    declares expected input predicates dynamic, asserts the request facts,
    runs the goal, and sends results back.
    """
    program_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".pl", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(program_text)
            program_path = tf.name

        prolog = Prolog()
        prolog.consult(program_path)

        # Input predicates such as triggered_by/2 or param_value/2 are supplied
        # as facts. If a rule calls one that is neither defined in the rule
        # files nor built in, declare it dynamic so it fails cleanly instead
        # of raising an existence error.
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
        result_queue.put(("ok", solutions))

    except Exception as e:
        result_queue.put(("error", str(e)))

    finally:
        if program_path and os.path.exists(program_path):
            os.remove(program_path)


class PrologService:
    """
    Executes reasoning requests with pyswip, one fresh Prolog engine per request.

    pyswip uses a single global database for every Prolog() instance in a
    process, so rule files loaded for one request would otherwise leak into
    the next. Each request runs in a spawned child process to avoid that.
    """

    def __init__(self, rule_index: dict[str, str]) -> None:
        self.rule_index = rule_index

    # ------------------------------------------------------------------
    # Naming and term formatting
    # ------------------------------------------------------------------

    def _sanitize_atom(self, s: str) -> str:
        """Ensures a string is a valid, safe Prolog atom name."""
        return re.sub(r"[^a-z0-9_]", "_", str(s).lower())

    def _normalize_id(self, rule_set_id: str) -> str:
        """Removes .rst or .pl extensions from the rule set ID."""
        return Path(rule_set_id).stem if "." in rule_set_id else rule_set_id

    @staticmethod
    def _quote_atom(value: str) -> str:
        escaped = value.replace("\\", "\\\\").replace("'", "\\'")
        return f"'{escaped}'"

    def _format_arg(self, value: Any) -> str:
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, str):
            return self._quote_atom(value)
        return str(value)

    def _format_term(self, key: str, value: Any) -> str:
        pred = self._sanitize_atom(key)
        if isinstance(value, list):
            args = ", ".join(self._format_arg(v) for v in value)
            return f"{pred}({args})"
        return f"{pred}({self._format_arg(value)})"

    # ------------------------------------------------------------------
    # Rule file handling
    # ------------------------------------------------------------------

    def _resolve_rule_path(self, rule_set_id: str) -> Path | None:
        path_str = self.rule_index.get(self._normalize_id(rule_set_id))
        if not path_str:
            path_str = self.rule_index.get(rule_set_id)
        return Path(path_str) if path_str else None

    def _build_discontiguous_header(self, source: str) -> str:
        """
        Declares discontiguous only for predicates that have clause heads in
        this file, so split clauses don't trigger warnings.
        """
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
        self, rule_path: Path, facts: dict[str, Any]
    ) -> tuple[str, list[str], list[tuple[str, int]]]:
        """
        Returns the program text, the fact terms to assert after loading, and
        the body-called predicates that may need to be declared dynamic.
        """
        source = rule_path.read_text(encoding="utf-8")
        ensure_sources_have_no_module_declaration(source, rule_path)

        dynamic_indicators: set[str] = set()
        fact_terms: list[str] = []

        for key, value in facts.items():
            pred = self._sanitize_atom(key)
            arity = len(value) if isinstance(value, list) else 1
            dynamic_indicators.add(f"{pred}/{arity}")
            fact_terms.append(self._format_term(key, value))

        header = self._build_discontiguous_header(source)
        if dynamic_indicators:
            header += ":- dynamic " + ", ".join(sorted(dynamic_indicators)) + ".\n"

        candidates = sorted(_collect_body_calls(source))
        return header + "\n" + source + "\n", fact_terms, candidates

    # ------------------------------------------------------------------
    # Query execution
    # ------------------------------------------------------------------

    def _query_in_fresh_engine(
        self,
        program_text: str,
        fact_terms: list[str],
        undefined_candidates: list[tuple[str, int]],
        goal: str,
    ) -> list[dict[str, str]]:
        # "spawn" starts a new interpreter, so each query gets its own pyswip
        # engine. Forked children would inherit the parent's loaded database.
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

    def get_predicate_signatures(self, rule_set_id: str) -> dict[str, dict[str, Any]]:
        """
        Analyzes the rule file to extract required arities and ground values
        for each predicate. This is the 'ground truth' used to constrain the LLM.
        """
        rule_path = self._resolve_rule_path(rule_set_id)
        if rule_path is None:
            return {}

        source = rule_path.read_text(encoding="utf-8")
        clean = re.sub(r"%[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)

        # Map of predicate_name -> {arity: set(allowed_values)}
        signatures: dict[str, dict[str, Any]] = {}

        # Find all clause heads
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

                # Extract ground atoms from the head if present
                # This is a simple split; complex terms would need a real parser
                for arg in args_raw.split(","):
                    arg = arg.strip()
                    if arg and not arg[0].isupper():  # Ground atom, not a variable
                        signatures[name]["values"].add(arg.strip("'"))

        # Convert sets to sorted lists for JSON serialization
        return {
            name: {"arity": data["arity"], "values": sorted(list(data["values"]))}
            for name, data in signatures.items()
        }

    def execute_reasoning(self, request: ReasoningRequest) -> ReasoningResponse:
        """
        Executes reasoning in a fresh pyswip engine for each request.
        """
        normalized_id = self._normalize_id(request.rule_set_id)
        rule_path = self._resolve_rule_path(request.rule_set_id)

        if rule_path is None:
            return ReasoningResponse(
                status="error",
                message=f"Rule set {request.rule_set_id!r} not found.",
            )

        subj_formatted = self._format_arg(request.goal.subject)
        obj_formatted = self._format_arg(request.goal.object)
        goal_str = f"{request.goal.predicate}({subj_formatted}, {obj_formatted})"

        try:
            program_text, fact_terms, candidates = self._build_program(
                rule_path, request.facts
            )
            logger.info(
                "Executing Isolated Query: %s using %s", goal_str, normalized_id
            )
            solutions = self._query_in_fresh_engine(
                program_text, fact_terms, candidates, goal_str
            )

        except TimeoutError as e:
            logger.error("Reasoning timeout: %s", e)
            return ReasoningResponse(status="error", message=str(e))

        except Exception as e:
            logger.error("Reasoning error: %s", e)
            return ReasoningResponse(status="error", message=str(e))

        if not solutions:
            # Analyze which external facts (candidates) were needed by the rule
            # but were not provided in the current request.facts.
            provided_facts = {self._sanitize_atom(k) for k in request.facts.keys()}
            missing_dependencies = [
                f"{name}/{arity}"
                for name, arity in candidates
                if self._sanitize_atom(name) not in provided_facts
            ]

            if missing_dependencies:
                dep_list = ", ".join(missing_dependencies)
                message = (
                    "Goal failed: No solutions found. This may be because some required "
                    "input facts are missing. The rule set refers to the following "
                    f"external predicates that were not provided in the request: {dep_list}. "
                    "Please verify if these conditions (e.g., timeouts, sensor states) "
                    "should be included in the 'facts' field."
                )
            else:
                message = "Goal failed: The logic was executed, but the condition is not true given the provided facts."

            return ReasoningResponse(
                status="success",
                result=None,
                message=message,
            )

        # A goal with no variables yields an empty binding dict; return True
        # so the success is still visible to the caller.
        return ReasoningResponse(status="success", result=solutions[0] or True)
