from datetime import date
import ast
import operator
import requests
import pandas as pd


TOOL_REGISTRY = {
    "current_date": {
        "description":
            "Returns the current date. Use only when the agent needs today's date."
    },

    "calculator": {
        "description":
            "Performs basic arithmetic calculations."
    },

    "csv_lookup": {
        "description":
            "Searches structured CSV data. Useful for catalogues, inventory, pricing and supplier data."
    },

    "weather": {
        "description":
            "Retrieves weather data from the keyless Open-Meteo public API."
    }
}


SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos
}


def current_date():
    return date.today().isoformat()


def _evaluate_expression(node):

    if isinstance(node, ast.Expression):
        return _evaluate_expression(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value

        raise ValueError("Only numbers are allowed.")

    if isinstance(node, ast.BinOp):

        operation = SAFE_OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Operator not allowed.")

        return operation(
            _evaluate_expression(node.left),
            _evaluate_expression(node.right)
        )

    if isinstance(node, ast.UnaryOp):

        operation = SAFE_OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Operator not allowed.")

        return operation(
            _evaluate_expression(node.operand)
        )

    raise ValueError("Unsafe mathematical expression.")


def calculator(expression):

    tree = ast.parse(
        expression,
        mode="eval"
    )

    return _evaluate_expression(tree)


def csv_lookup(csv_path, column, value):

    df = pd.read_csv(csv_path)

    if column not in df.columns:
        return {
            "error": f"Column '{column}' does not exist."
        }

    matches = df[
        df[column]
        .astype(str)
        .str.contains(
            str(value),
            case=False,
            na=False
        )
    ]

    return matches.head(10).to_dict(
        orient="records"
    )


def weather(latitude, longitude):

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,weather_code"
    }

    response = requests.get(
        url,
        params=params,
        timeout=10
    )

    response.raise_for_status()

    return response.json().get(
        "current",
        {}
    )


def tool_registry_for_prompt():

    lines = []

    for name, details in TOOL_REGISTRY.items():

        lines.append(
            f"- {name}: {details['description']}"
        )

    return "\n".join(lines)