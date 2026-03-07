import warnings


def evaluate_ufl_expression(expr, fallback_val=0.0):
    """
    Helper function to evaluate UFL expressions to float values.

    Args:
        expr: UFL expression to evaluate
        fallback_val: Default value if evaluation fails

    Returns:
        float: Evaluated value
    """
    try:
        return float(expr)
    except (TypeError, AttributeError):
        warnings.warn(f"Could not evaluate UFL expression to float. Returning fallback value {fallback_val}.")
        return fallback_val