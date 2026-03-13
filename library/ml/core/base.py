import inspect
from typing import Dict, Any


class BaseEstimator:
    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        params = {}

        signature = inspect.signature(self.__init__)
        for name in signature.parameters:
            if name == "self":
                continue

            value = getattr(self, name, None)
            params[name] = value

            if deep and hasattr(value, "get_params"):
                nested_params = value.get_params().items()
                for nested_name, nested_value in nested_params:
                    params[f"{name}__{nested_name}"] = nested_value

        return params

    def set_params(self, **params) -> BaseEstimator:
        for key, value in params.items():
            if "__" in key:
                name, sub_name = key.split("__", 1)
                sub_object = getattr(self, name)
                sub_object.set_params(**{sub_name: value})
            else:
                setattr(self, key, value)

        return self

    def __repr__(self) -> str:
        params = self.get_params(deep=False)
        param_str = ", ".join(f"{k}={v!r}" for k, v in params.items())
        return f"{self.__class__.__name__}({param_str})"