from __future__ import annotations

import asyncio
import multiprocessing
import re
import tempfile
import traceback

from pathlib import Path
from typing import Any

from langchain_prolog import (
    PrologConfig,
    PrologRunnable,
)

from ...data_models import PipelineContext
from .prolog_syntax import safe_atom


MAX_RETURNED_SOLUTIONS = 10
PROLOG_TIME_LIMIT_SECONDS = 20.0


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


def normalize_prolog_result(result: Any) -> dict[str, Any]:
    """
    Ensures the result is ALWAYS a JSON-serializable dictionary.
    This prevents 500 errors during FastAPI response serialization.
    """
    if result is False or result is None or result == []:
        return {
            "status": "failure",
            "result": False,
            "truncated": False,
        }

    if isinstance(result, list):
        return {
            "status": "success",
            "result": result[:MAX_RETURNED_SOLUTIONS],
            "truncated": len(result) > MAX_RETURNED_SOLUTIONS,
        }

    # If it's a custom object, try to convert to dict, otherwise stringify
    if hasattr(result, "__dict__"):
        return {
            "status": "success",
            "result": result.__dict__,
            "truncated": False,
        }

    return {
        "status": "success",
        "result": str(result),
        "truncated": False,
    }


def ensure_sources_have_no_module_declaration(
    source: str,
    path: Path,
) -> None:

    if re.search(
        r"(?m)^\s*:-\s*module\s*\(",
        source,
    ):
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


def dynamic_declaration(
    artifacts: list[Any],
) -> dict[str, str]:
    # 1. Start with the system predicates that are used but not defined in rule files
    indicators: set[str] = {"param_value/2"}
    discontiguous_indicators: set[str] = {"param_value/2"}

    for artifact in artifacts:
        source = artifact.prolog_path.read_text(encoding="utf-8")
        ensure_sources_have_no_module_declaration(source, artifact.prolog_path)

        # Remove comments to avoid parsing them as rules
        clean_source = re.sub(r"%[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)

        # Pattern to find predicates: lowercase name followed by optional (args)
        # This is a simplified regex for demonstration; in a real scenario,
        # a more robust parser might be needed for complex nested terms.
        predicate_pattern = re.compile(r"([a-z][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?")

        # Split by clause (clauses end with '.')
        clauses = re.findall(r"(?s)(.*?\.)", clean_source)

        for clause in clauses:
            # Find all potential predicates in the entire clause (head and body)
            matches = predicate_pattern.findall(clause)

            for predicate, arguments in matches:
                # Skip if it's just a single character or looks like a keyword (optional refinement)
                if not predicate:
                    continue

                # Calculate arity
                # If arguments is empty string, arity is 0 (for predicates like 'my_pred.')
                # If arguments has content, calculate arity using _top_level_arity
                arity = (
                    0
                    if not arguments or not arguments.strip()
                    else _top_level_arity(arguments)
                )

                # Special case: if the clause is a fact (no ':-'), the predicate is the head.
                # If the clause is a rule, we want to collect everything.
                indicator = f"{predicate}/{arity}"
                indicators.add(indicator)
                discontiguous_indicators.add(indicator)

    # 2. Construct the Prolog strings
    result = {}
    if indicators:
        result["dynamic"] = (
            ":- dynamic " + ",\n           ".join(sorted(indicators)) + "."
        )
    if discontiguous_indicators:
        result["discontiguous"] = (
            ":- discontiguous "
            + ",\n           ".join(sorted(discontiguous_indicators))
            + "."
        )

    return result


def write_combined_program(
    context: PipelineContext,
    directory: Path,
) -> Path:

    program_path = directory / "query_program.pl"

    lines = []

    # Get both dynamic and discontiguous declarations
    declarations = dynamic_declaration(context.rule_files)
    if "dynamic" in declarations:
        lines.append(declarations["dynamic"])
    if "discontiguous" in declarations:
        lines.append(declarations["discontiguous"])

    for artifact in context.rule_files:

        source = artifact.prolog_path.read_text(encoding="utf-8")

        ensure_sources_have_no_module_declaration(
            source,
            artifact.prolog_path,
        )

        lines.append(f":- include({safe_atom(str(artifact.prolog_path))}).")

    if context.graph_facts.strip():
        lines.append(context.graph_facts)

    program_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    return program_path


def _prolog_worker(rules_file: str, goal: str, connection: Any) -> None:
    try:
        config = PrologConfig(rules_file=rules_file)
        runnable = PrologRunnable(prolog_config=config)
        result = runnable.invoke(goal)
        # Normalize BEFORE sending through the pipe
        connection.send(normalize_prolog_result(result))
    except Exception as exc:
        # Send the exception as a structured dict, not a raw exception object
        connection.send(
            {
                "status": "exception",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(limit=5),
            }
        )
    finally:
        connection.close()


def run_prolog_isolated(
    rules_file: Path,
    goal: str,
    timeout_seconds: float,
) -> dict[str, Any]:

    context = multiprocessing.get_context("spawn")

    receive_connection, send_connection = context.Pipe(duplex=False)

    process = context.Process(
        target=_prolog_worker,
        args=(
            str(rules_file),
            goal,
            send_connection,
        ),
        daemon=True,
    )

    process.start()
    send_connection.close()

    try:

        if not receive_connection.poll(timeout_seconds):

            process.terminate()
            process.join(timeout=2)

            if process.is_alive():
                process.kill()
                process.join()

            return {
                "status": "timeout",
                "timeout_seconds": timeout_seconds,
                "error": "Prolog execution timed out.",
            }

        try:
            result = receive_connection.recv()

        except EOFError:
            result = {
                "status": "exception",
                "error_type": "WorkerExit",
                "error": (f"Worker exited with code " f"{process.exitcode}."),
            }

        process.join(timeout=2)

        if process.is_alive():
            process.terminate()
            process.join()

        return result

    finally:

        receive_connection.close()

        if process.is_alive():
            process.terminate()
            process.join(timeout=2)


class PrologService:  # pylint: disable=too-few-public-methods

    def __init__(
        self,
        timeout_seconds: float = PROLOG_TIME_LIMIT_SECONDS,
    ):
        self.timeout_seconds = timeout_seconds

    async def execute(
        self,
        context: PipelineContext,
        goal: str,
    ) -> dict[str, Any]:

        with tempfile.TemporaryDirectory(prefix="copter-prolog-") as temp_dir:

            rules_file = write_combined_program(
                context,
                Path(temp_dir),
            )

            return await asyncio.to_thread(
                run_prolog_isolated,
                rules_file,
                goal,
                self.timeout_seconds,
            )
