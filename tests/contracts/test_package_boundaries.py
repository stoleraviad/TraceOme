"""Architectural contract smoke tests for TraceOme package layout."""

from __future__ import annotations

import importlib

EXPECTED_PACKAGES = (
    "traceome",
    "traceome.domain",
    "traceome.engine",
    "traceome.agents",
    "traceome.adapters",
    "traceome.workflows",
    "traceome.workflows.planning",
    "traceome.workflows.execution",
    "traceome.workflows.investigation",
    "traceome.workflows.reporting",
    "traceome.interfaces",
)


def test_all_top_level_architecture_packages_import_cleanly() -> None:
    for module_name in EXPECTED_PACKAGES:
        module = importlib.import_module(module_name)
        assert module.__name__ == module_name
