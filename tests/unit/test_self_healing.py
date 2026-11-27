"""
Unit Tests for Self-Healing Engine.
"""

from aiswarm.core.self_healing import FailureCategory, SelfHealingEngine


def test_classify_missing_import():
    """ModuleNotFoundError should be classified as MISSING_IMPORT."""
    stderr = "Traceback:\nModuleNotFoundError: No module named 'requests'"
    classified = SelfHealingEngine.classify_failure(stderr)
    assert classified["category"] == FailureCategory.MISSING_IMPORT
    assert classified["missing_package"] == "requests"
    assert classified["auto_fixable"] is True


def test_classify_syntax_error():
    """SyntaxError should be classified as SYNTAX_ERROR."""
    stderr = "SyntaxError: invalid syntax line 4"
    classified = SelfHealingEngine.classify_failure(stderr)
    assert classified["category"] == FailureCategory.SYNTAX_ERROR
    assert classified["auto_fixable"] is True


def test_auto_repair_missing_import():
    """Missing import should generate an auto-repair patch."""
    engine = SelfHealingEngine()
    failure = {"category": FailureCategory.MISSING_IMPORT, "missing_package": "json"}
    code = "data = json.loads('{}')"
    repaired = engine.attempt_auto_repair(code, failure)
    assert repaired["repaired"] is True
    assert "import json" in repaired["code"]


def test_classify_type_error():
    """TypeError or AttributeError should be classified as TYPE_ERROR."""
    stderr = "TypeError: unsupported operand type(s) for +: 'int' and 'str'"
    classified = SelfHealingEngine.classify_failure(stderr)
    assert classified["category"] == FailureCategory.TYPE_ERROR
    assert classified["auto_fixable"] is False


def test_classify_assertion_failure():
    """AssertionError or FAILED should be classified as ASSERTION_FAILURE."""
    stderr = "AssertionError: expected 42 but got 0\nFAILED tests/test_calc.py"
    classified = SelfHealingEngine.classify_failure(stderr)
    assert classified["category"] == FailureCategory.ASSERTION_FAILURE
    assert classified["auto_fixable"] is False


def test_classify_timeout():
    """Timeout should be classified as TIMEOUT."""
    stderr = "Test run timed out after 120s"
    classified = SelfHealingEngine.classify_failure(stderr)
    assert classified["category"] == FailureCategory.TIMEOUT
    assert classified["auto_fixable"] is False


def test_auto_repair_skips_when_not_applicable():
    """Auto repair should return un-modified code when category is not auto-fixable."""
    engine = SelfHealingEngine()
    failure = {"category": FailureCategory.TYPE_ERROR}
    code = "x = 1 + 'a'"
    repaired = engine.attempt_auto_repair(code, failure)
    assert repaired["repaired"] is False
    assert repaired["code"] == code
