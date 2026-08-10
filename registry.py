"""Tool registry — @tool builds the JSON schema from the function itself."""

import inspect

REGISTRY: dict[str, callable] = {}
SCHEMAS: dict[str, dict] = {}

TYPE_MAP = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Split into (description, {param: description})."""
    if not doc:
        return "", {}

    lines = [line.strip() for line in doc.strip().split("\n")]

    description_lines = []
    param_docs = {}

    for line in lines:
        # "path: the file to read" is a param, "Args:" is not
        if ":" in line and not line.endswith(":"):
            name, _, desc = line.partition(":")
            name = name.strip()
            if name.isidentifier():
                param_docs[name] = desc.strip()
                continue
        if line:
            description_lines.append(line)

    return " ".join(description_lines), param_docs


def tool(fn):
    """Register fn as a tool, schema generated from its signature."""
    name = fn.__name__
    description, param_docs = _parse_docstring(fn.__doc__)

    properties = {}
    required = []

    for param_name, param in inspect.signature(fn).parameters.items():
        properties[param_name] = {
            "type": TYPE_MAP.get(param.annotation, "string"),
            "description": param_docs.get(param_name, param_name),
        }
        # no default means the model has to supply it
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    SCHEMAS[name] = {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }

    REGISTRY[name] = fn
    return fn


def get_schemas() -> list[dict]:
    return list(SCHEMAS.values())


def dispatch(name: str, args: dict) -> str:
    """Run a tool by name. Replaces the if/elif chain."""
    fn = REGISTRY.get(name)
    if fn is None:
        return f"unknown tool: {name}"

    try:
        result = fn(**args)
    except Exception as e:
        # hand the error back to the model rather than killing the run
        return f"tool '{name}' failed: {type(e).__name__}: {e}"

    return result if isinstance(result, str) else str(result)
