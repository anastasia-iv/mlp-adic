"""Explicit adapter for a caller-supplied A2 implementation."""

import importlib


class A2Adapter:
    """Load a factory implementing our OptimizerProtocol, without copying A2.

    No certification is inferred from this wrapper. The caller must establish
    the external optimizer's assumptions for the objective separately.
    """

    def __new__(cls, module: str, factory: str, **options):
        return getattr(importlib.import_module(module), factory)(**options)
