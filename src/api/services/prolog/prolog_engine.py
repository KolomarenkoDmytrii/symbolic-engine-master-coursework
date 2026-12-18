"""Engine for executing Prolog queries in isolated processes."""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import queue
import tempfile
from typing import Final, TypedDict, Literal

from pyswip import Prolog

from .prolog_utils import PrologArg, PredicateArity

logger = logging.getLogger(__name__)

# Configuration constants
MAX_RETURNED_SOLUTIONS: Final[int] = 10
PROLOG_TIME_LIMIT_SECONDS: Final[float] = 40.0

DIAGNOSTIC_RULES: Final[str] = r"""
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
        ; Missing = [Goal] 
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
"""Diagnostic rules used to identify missing facts in the Knowledge Graph"""


class MissingFact(TypedDict):
    """A description of a missing fact for Prolog query execution (thus is it failed)
    with corresponding predicate name and its arguments.

    Attributes:
        predicate (str): A predicate name of the fact.
        args (list[PrologArg]): A list of the predicate arguments.
    """

    predicate: str
    args: list[PrologArg]


class QueryPayload(TypedDict):
    """Result of executing a Prolog query.

    Attributes:
        solutions (list[dict[str, str]]): Query results, each mapping Prolog
            variable names to their string representations. The keys depend on
            the variables in the query.
        missing_facts (list[MissingFact]): Facts identified as missing when
            the query returns no solutions. Each item contains a predicate
            name and its arguments.
    """

    solutions: list[dict[str, str]]
    missing_facts: list[MissingFact]


WorkerMessage = tuple[Literal["ok"], QueryPayload] | tuple[Literal["error"], str]


def _run_diagnostic(prolog: Prolog, goal: str) -> list[MissingFact]:
    """Runs the diagnostic engine to identify missing KG facts.

    Args:
        prolog (Prolog): The active Prolog engine.
        goal (str): The original query goal.

    Returns:
        list[MissingFact]: A list of missing facts.
    """
    diagnostic_query = f"kg_missing_fact(({goal}), Name, Arity, ArgsJson)"
    seen: set[tuple[str, tuple[PrologArg, ...]]] = set()
    missing_facts: list[MissingFact] = []

    for solution in prolog.query(
        diagnostic_query,
        catcherrors=False,
        maxresult=MAX_RETURNED_SOLUTIONS,
    ):
        predicate = str(solution["Name"])
        try:
            args = json.loads(str(solution["ArgsJson"]))
        except json.JSONDecodeError:
            continue

        key = (predicate, tuple(args))
        if key not in seen:
            seen.add(key)
            missing_facts.append({"predicate": predicate, "args": args})

    return missing_facts


def _run_in_fresh_engine(
    program_text: str,
    fact_terms: list[str],
    undefined_candidates: list[PredicateArity],
    goal: str,
    result_queue: multiprocessing.Queue,
) -> None:
    """The target function executed in a spawned process to ensure a fresh Prolog engine.

    Args:
        program_text (str): The complete Prolog program including diagnostic rules.
        fact_terms (list[str]): List of Prolog facts to assert.
        undefined_candidates (list[PredicateArity]): Predicates that should be declared dynamic.
        goal (str): The Prolog query to execute.
        result_queue (multiprocessing.Queue): Queue to send the result back to the parent.
    """
    program_path: str | None = None
    try:
        # Write program to temporary file for consultation
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".pl", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(program_text)
            program_path = tf.name

        prolog = Prolog()
        prolog.consult(program_path)

        # Ensure external predicates are defined as dynamic to avoid existence errors
        for name, arity in undefined_candidates:
            check = f"functor(H, {name}, {arity}), \\+ predicate_property(H, defined)"
            if list(prolog.query(check, catcherrors=False)):
                prolog.dynamic(f"{name}/{arity}")

        # Assert ground facts
        for term in fact_terms:
            prolog.assertz(term)

        # Execute the main goal
        solutions = [
            {str(k): str(v) for k, v in solution.items()}
            for solution in prolog.query(
                goal,
                catcherrors=False,
                maxresult=MAX_RETURNED_SOLUTIONS,
            )
        ]

        missing_facts: list[MissingFact] = []
        if not solutions:
            missing_facts = _run_diagnostic(prolog, goal)

        result_queue.put(
            ("ok", {"solutions": solutions, "missing_facts": missing_facts})
        )
    except Exception as e:  # pylint: disable=broad-exception-caught
        # Catching Exception here is necessary to ensure any crash in the worker
        # process is reported back to the parent via the queue, preventing the
        # parent from hanging until the timeout.
        result_queue.put(("error", str(e)))
    finally:
        if program_path and os.path.exists(program_path):
            os.remove(program_path)


def execute_prolog_query(
    program_text: str,
    fact_terms: list[str],
    undefined_candidates: list[PredicateArity],
    goal: str,
) -> QueryPayload:
    """Executes a Prolog query in a separate process to prevent engine pollution.

    Args:
        program_text (str): The full Prolog source code.
        fact_terms (list[str]): Facts to be added to the engine.
        undefined_candidates (list[PredicateArity]): Predicate signatures to mark dynamic.
        goal (str): The query to run.

    Returns:
        QueryPayload: Result of executing a Prolog query. It contains
        `solutions` and `missing_facts` fields.

    Raises:
        TimeoutError: If the process exceeds PROLOG_TIME_LIMIT_SECONDS.
        RuntimeError: If the Prolog engine encounters an unhandled exception.
    """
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
    except queue.Empty as exc:
        process.terminate()
        process.join()
        raise TimeoutError(
            f"Query exceeded {PROLOG_TIME_LIMIT_SECONDS} seconds."
        ) from exc

    process.join()

    if status == "error":
        raise RuntimeError(f"Prolog Engine Error: {payload}")

    return payload
