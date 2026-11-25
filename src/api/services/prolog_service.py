from __future__ import annotations

from typing import Any

import asyncio
import multiprocessing
import re
import tempfile
import traceback
import logging
from pathlib import Path

# from langchain_prolog import (
#     PrologConfig,
#     PrologRunnable,
# )
from pyswip import Prolog

from ...data_models import PipelineContext
from .prolog_syntax import safe_atom
from ..schemas import ReasoningRequest, ReasoningResponse, Goal

MAX_RETURNED_SOLUTIONS = 10
PROLOG_TIME_LIMIT_SECONDS = 20.0


logger = logging.getLogger(__name__)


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


# def _prolog_worker(rules_file: str, goal: str, connection: Any) -> None:
#     try:
#         config = PrologConfig(rules_file=rules_file)
#         runnable = PrologRunnable(prolog_config=config)
#         result = runnable.invoke(goal)
#         # Normalize BEFORE sending through the pipe
#         connection.send(normalize_prolog_result(result))
#     except Exception as exc:
#         # Send the exception as a structured dict, not a raw exception object
#         connection.send(
#             {
#                 "status": "exception",
#                 "error_type": type(exc).__name__,
#                 "error": str(exc),
#                 "traceback": traceback.format_exc(limit=5),
#             }
#         )
#     finally:
#         connection.close()


# def run_prolog_isolated(
#     rules_file: Path,
#     goal: str,
#     timeout_seconds: float,
# ) -> dict[str, Any]:

#     context = multiprocessing.get_context("spawn")

#     receive_connection, send_connection = context.Pipe(duplex=False)

#     process = context.Process(
#         target=_prolog_worker,
#         args=(
#             str(rules_file),
#             goal,
#             send_connection,
#         ),
#         daemon=True,
#     )

#     process.start()
#     send_connection.close()

#     try:

#         if not receive_connection.poll(timeout_seconds):

#             process.terminate()
#             process.join(timeout=2)

#             if process.is_alive():
#                 process.kill()
#                 process.join()

#             return {
#                 "status": "timeout",
#                 "timeout_seconds": timeout_seconds,
#                 "error": "Prolog execution timed out.",
#             }

#         try:
#             result = receive_connection.recv()

#         except EOFError:
#             result = {
#                 "status": "exception",
#                 "error_type": "WorkerExit",
#                 "error": (f"Worker exited with code " f"{process.exitcode}."),
#             }

#         process.join(timeout=2)

#         if process.is_alive():
#             process.terminate()
#             process.join()

#         return result

#     finally:

#         receive_connection.close()

#         if process.is_alive():
#             process.terminate()
#             process.join(timeout=2)


# class PrologService:  # pylint: disable=too-few-public-methods

#     def __init__(
#         self,
#         timeout_seconds: float = PROLOG_TIME_LIMIT_SECONDS,
#     ):
#         self.timeout_seconds = timeout_seconds

#     async def execute(
#         self,
#         context: PipelineContext,
#         goal: str,
#     ) -> dict[str, Any]:

#         with tempfile.TemporaryDirectory(prefix="copter-prolog-") as temp_dir:

#             rules_file = write_combined_program(
#                 context,
#                 Path(temp_dir),
#             )

#             return await asyncio.to_thread(
#                 run_prolog_isolated,
#                 rules_file,
#                 goal,
#                 self.timeout_seconds,
#             )


# def is_prolog_variable(s: str) -> bool:
#     """Checks if a string follows Prolog variable naming (starts with Uppercase)."""
#     if not s:
#         return False
#     return s[0].isupper() or s[0] == "_"


# def slugify_atom(s: str) -> str:
#     """Converts a string into a valid lowercase snake_case atom."""
#     # Replace non-alphanumeric characters with underscores and lowercase everything
#     s = re.sub(r"[^a-zA-Z0-9]+", "_", s)
#     return s.strip("_").lower()


# def render_predicate(pred: PrologPredicate) -> str:
#     """Pure rendering with automatic atomification of non-variable arguments."""
#     processed_args = []
#     for arg in pred.args:
#         val = arg.value
#         # FIX: If it's not a variable, force it to be a lowercase atom
#         if not is_prolog_variable(val):
#             processed_args.append(slugify_atom(val))
#         else:
#             processed_args.append(val)

#     args_str = ", ".join(processed_args)
#     return f"{pred.name}({args_str})"


class PrologService:
    def __init__(self, rule_index: Dict[str, str]):
        # self.prolog = Prolog()
        # self.rule_index = rule_index
        # self.current_module = None
        # self.loaded_modules = set()

        self.rule_index = rule_index

    def _sanitize_atom(self, s: str) -> str:
        """Ensures a string is a valid, safe Prolog atom (lowercase, no special chars)."""
        s = str(s).lower()
        return re.sub(r"[^a-z0-9_]", "_", s)

    def _normalize_id(self, rule_set_id: str) -> str:
        """Removes .rst or .pl extensions from the rule set ID."""
        return Path(rule_set_id).stem if "." in rule_set_id else rule_set_id

    def _format_term(self, key: str, value: Any) -> str:
        # ... (Same implementation as before) ...
        safe_key = self._sanitize_atom(key)
        if isinstance(value, list):
            args = [
                (
                    f"'{v}'"
                    if isinstance(v, str)
                    else str(v).lower() if isinstance(v, bool) else str(v)
                )
                for v in value
            ]
            return f"{safe_key}({', '.join(args)})"

        if isinstance(value, str):
            return f"{safe_key}('{value}')"
        elif isinstance(value, bool):
            return f"{safe_key}({str(value).lower()})"
        else:
            return f"{safe_key}({value})"

    # def _switch_module(self, rule_set_id: str) -> str:
    #     module_name = f"mod_{self._sanitize_atom(rule_set_id)}"

    #     # Normalize rule_set_id by removing common extensions
    #     lookup_id = rule_set_id
    #     if lookup_id.endswith((".rst", ".pl")):
    #         lookup_id = Path(lookup_id).stem

    #     path_str = self.rule_index.get(lookup_id)
    #     # Fallback to original id if stem lookup fails
    #     if not path_str:
    #         path_str = self.rule_index.get(rule_set_id)

    #     if not path_str:
    #         raise ValueError(f"Rule set {rule_set_id!r} not found.")

    #     # Load each rule file once. Do not call the nonexistent execute()
    #     # or assume that consulting a file creates a module automatically.
    #     if module_name not in self.loaded_modules:
    #         self.prolog.consult(str(Path(path_str)))
    #         self.loaded_modules.add(module_name)

    #     return module_name

    # def execute_reasoning(self, request: ReasoningRequest) -> ReasoningResponse:
    #     active_module = ""
    #     injected: list[str] = []

    #     try:
    #         active_module = self._switch_module(request.rule_set_id)

    #         # Declare the injected predicates dynamic, then assert their facts.
    #         for key, value in request.facts.items():
    #             pred_name = self._sanitize_atom(key)
    #             arity = len(value) if isinstance(value, list) else 1

    #             self.prolog.dynamic(f"{active_module}:{pred_name}/{arity}")

    #             term = self._format_term(key, value)
    #             self.prolog.assertz(f"{active_module}:{term}")
    #             injected.append(term)

    #         goal_str = f"{active_module}:{request.goal.to_prolog_string()}"
    #         logger.info("Executing Query: %s", goal_str)

    #         query_results = list(self.prolog.query(goal_str))

    #         if not query_results:
    #             return ReasoningResponse(
    #                 status="success",
    #                 result=None,
    #                 message="No solutions found (Goal failed).",
    #             )

    #         return ReasoningResponse(
    #             status="success",
    #             result=query_results[0],
    #         )

    #     except Exception as e:
    #         logger.error("Reasoning error: %s", e)
    #         return ReasoningResponse(status="error", message=str(e))

    #     finally:
    #         # Retract each exact injected fact; don't assume every predicate is arity 1.
    #         if active_module:
    #             for term in injected:
    #                 try:
    #                     self.prolog.retract(f"{active_module}:{term}")
    #                 except Exception as cleanup_err:
    #                     logger.error("Cleanup failed for %s: %s", term, cleanup_err)
    def execute_reasoning(self, request: ReasoningRequest) -> ReasoningResponse:
        """
        Executes reasoning in a fresh Prolog session to avoid predicate collisions.
        """
        # 1. Normalize the ID (e.g., 'radio-failsafe.rst' -> 'radio-failsafe')
        normalized_id = self._normalize_id(request.rule_set_id)

        # 2. Resolve path from index
        path_str = self.rule_index.get(normalized_id)
        if not path_str:
            # Fallback to original id
            path_str = self.rule_index.get(request.rule_set_id)

        if not path_str:
            return ReasoningResponse(
                status="error", message=f"Rule set {request.rule_set_id!r} not found."
            )

        try:
            # Initialize a fresh Prolog instance for this request to ensure isolation
            # This prevents "Redefined static procedure" warnings and logic crosstalk
            prolog = Prolog()

            # --- FIX START: Handle discontiguous predicates ---
            # We use the existing dynamic_declaration logic to find all predicates in the file
            # and tell Prolog they are discontiguous before loading the file.
            from pathlib import Path

            # Wrap the artifact in a simple object to satisfy dynamic_declaration's expected interface
            class MockArtifact:
                def __init__(self, path):
                    self.prolog_path = path

            artifact = MockArtifact(Path(path_str))
            declarations = dynamic_declaration([artifact])

            if "discontiguous" in declarations:
                # The directive is like ':- discontiguous pred1/2, pred2/1.'
                # In pyswip, we can execute this via assertz or simply by consulting a temporary
                # string/file. The cleanest way is to use prolog.assertz on the directives
                # if they are formatted as goals, but since they are directives,
                # we'll create a small temporary header.
                header = declarations["discontiguous"] + "\n"
                if "dynamic" in declarations:
                    header += declarations["dynamic"] + "\n"

                # To execute directives, we can write them to a temp file and consult it,
                # or use a trick with assertz if the engine supports it.
                # Since we already have the file path, we'll prepend these to the consult
                # by creating a temporary combined file for the session.
                import tempfile

                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".pl", delete=False
                ) as tf:
                    tf.write(header)
                    tf.write(Path(path_str).read_text(encoding="utf-8"))
                    temp_path = tf.name

                prolog.consult(temp_path)
                # Cleanup temp file after consulting
                try:
                    os.remove(temp_path)
                except:
                    pass
            else:
                prolog.consult(str(Path(path_str)))
            # --- FIX END ---

            # Consult the specific rule file
            prolog.consult(str(Path(path_str)))

            # Injected facts: since we are in a fresh session, we don't need module prefixes
            # unless the .pl files themselves are designed as modules.
            # Most of our .pl files are flat fact lists.
            injected = []
            for key, value in request.facts.items():
                pred_name = self._sanitize_atom(key)
                arity = len(value) if isinstance(value, list) else 1

                prolog.dynamic(f"{pred_name}/{arity}")
                term = self._format_term(key, value)
                prolog.assertz(term)
                injected.append(term)

            # Execute query on the clean state
            goal_str = request.goal.to_prolog_string()
            logger.info(
                "Executing Isolated Query: %s using %s", goal_str, normalized_id
            )

            query_results = list(prolog.query(goal_str, maxresult=5))

            if not query_results:
                return ReasoningResponse(
                    status="success",
                    result=None,
                    message="No solutions found (Goal failed).",
                )

            return ReasoningResponse(
                status="success",
                result=query_results[0],
            )

        except Exception as e:
            logger.error("Reasoning error: %s", e)
            return ReasoningResponse(status="error", message=str(e))
