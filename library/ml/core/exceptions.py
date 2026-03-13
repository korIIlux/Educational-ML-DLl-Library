

class LibError(Exception):
    pass


class NotFittedError(LibError):

    def __init__(self, estimator_name: str):
        message = (
            f"This {estimator_name} has not been fitted yet. "
            f"Call 'fit(X, y)' before using this estimator"
        )
        super().__init__(message)


class InvalidShapeError(LibError):

    def __init__(self, message: str = "Input arrays have incompatible shapes"):
        super().__init__(message)


class ConvergenceError(LibError):

    def __init__(self, message: str = "Model failed to converge"):
        super().__init__(message)


class InvalidParameterError(LibError):

    def __init__(self, param_name: str, message: str = None):
        if message is None:
            message = f"Invalid value provided for parameter '{param_name}'."
        super().__init__(message)