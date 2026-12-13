"""Smoke test verifying all functional packages import cleanly."""

import importlib

import pytest

MODULE_NAMES = [
    "agent_memory",
    "agent_memory.data",
    "agent_memory.operational",
    "agent_memory.operational.store",
    "agent_memory.operational.mcp",
    "agent_memory.operational.agent",
    "agent_memory.governed",
    "agent_memory.eval",
]


@pytest.mark.parametrize("module_name", MODULE_NAMES)
def test_functional_module_imports_cleanly(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module.__doc__
