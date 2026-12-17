"""Common utilities that is used by `services.prolog` module."""

import re

# Define a type for valid Prolog arguments to avoid using Any
# PrologArg = Union[str, int, float, bool, None]
PrologArg = str | int | float | bool | None


def quote_atom(value: str) -> str:
    """Escapes and quotes a string for use as a Prolog atom.

    Args:
        value (str): The string to quote.

    Returns:
        str: The quoted Prolog atom.
    """
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def sanitize_atom(s: str) -> str:
    """Sanitizes a string to be a valid Prolog atom.

    Args:
        s (str): The input string.

    Returns:
        str: A lowercase alphanumeric string with non-compliant
            characters replaced by underscores.
    """
    return re.sub(r"[^a-z0-9_]", "_", str(s).lower())


def format_arg(value: str | int | float | bool | None) -> str:
    """Convert a Python value to a valid Prolog term.

    Args:
        value (PrologArg): The value to format.

    Returns:
        str: The formatted Prolog term.
    """
    if value is None:
        return "undefined"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        if re.fullmatch(r"[a-z][a-zA-Z0-9_]*", value):
            return value
        return quote_atom(value)
    return quote_atom(str(value))


def calculate_arity(arguments: str) -> int:
    """Calculates the arity of a Prolog predicate argument list.

    Args:
        arguments (str): The comma-separated arguments string.

    Returns:
        int: The number of arguments found.
    """
    if not arguments or not arguments.strip():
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
