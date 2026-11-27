"""Unit tests for the Task schema."""

from __future__ import annotations


from aiswarm.schemas.task import (
    Task,
    TaskState,
    CriticReview,
    ReviewDecision,
    CompilerOutput,
    TestOutput,
)


class TestTask:
    def test_default_state_is_new(self) -> None:
        task = Task(title="T", description="D")
        assert task.state == TaskState.NEW

    def test_task_id_is_generated(self) -> None:
        t1 = Task(title="T1", description="D")
        t2 = Task(title="T2", description="D")
        assert t1.task_id != t2.task_id

    def test_is_approved_majority(self) -> None:
        task = Task(title="T", description="D")
        task.reviews = [
            CriticReview(
                critic_role="architecture", decision=ReviewDecision.APPROVE, production_ready=True
            ),
            CriticReview(
                critic_role="performance", decision=ReviewDecision.APPROVE, production_ready=True
            ),
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.REJECT,
                production_ready=False,
                fatal_flaw="sql injection",
            ),
        ]
        assert task.is_approved()  # 2/3 approve

    def test_is_not_approved_minority(self) -> None:
        task = Task(title="T", description="D")
        task.reviews = [
            CriticReview(
                critic_role="architecture", decision=ReviewDecision.APPROVE, production_ready=True
            ),
            CriticReview(
                critic_role="performance",
                decision=ReviewDecision.REJECT,
                production_ready=False,
                fatal_flaw="O(n^2)",
            ),
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.REJECT,
                production_ready=False,
                fatal_flaw="hardcoded key",
            ),
        ]
        assert not task.is_approved()

    def test_security_veto(self) -> None:
        task = Task(title="T", description="D")
        task.reviews = [
            CriticReview(
                critic_role="architecture", decision=ReviewDecision.APPROVE, production_ready=True
            ),
            CriticReview(
                critic_role="performance", decision=ReviewDecision.APPROVE, production_ready=True
            ),
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.REJECT,
                production_ready=False,
                fatal_flaw="RCE",
            ),
        ]
        assert task.is_security_vetoed()
        # Even though majority approves, security veto exists

    def test_no_security_veto_when_approved(self) -> None:
        task = Task(title="T", description="D")
        task.reviews = [
            CriticReview(
                critic_role="security", decision=ReviewDecision.APPROVE, production_ready=True
            ),
        ]
        assert not task.is_security_vetoed()

    def test_rejection_reasons(self) -> None:
        task = Task(title="T", description="D")
        task.reviews = [
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.REJECT,
                production_ready=False,
                fatal_flaw="eval on input",
                mandatory_fix="Use ast.literal_eval instead",
            ),
        ]
        reasons = task.rejection_reasons()
        assert len(reasons) == 1
        assert "security" in reasons[0]
        assert "eval on input" in reasons[0]

    def test_rejection_reasons_includes_security_violations_and_metadata(self) -> None:
        task = Task(title="Security scan test", description="Testing metadata violations")
        task.metadata["security_violations"] = ["HIGH: Hardcoded secret"]
        task.metadata["precheck_issues"] = ["Syntax error on line 4"]
        reasons = task.rejection_reasons()
        assert len(reasons) == 2
        assert any("HIGH: Hardcoded secret" in r for r in reasons)
        assert any("Syntax error on line 4" in r for r in reasons)

    def test_serialization_roundtrip(self) -> None:
        task = Task(title="Round-trip test", description="Testing serialization")
        task.generated_code = "def hello(): return 'world'"
        json_str = task.model_dump_json()
        restored = Task.model_validate_json(json_str)
        assert restored.task_id == task.task_id
        assert restored.title == task.title
        assert restored.generated_code == task.generated_code

    def test_compiler_output_structure(self) -> None:
        out = CompilerOutput(
            success=True, stdout="OK", stderr="", exit_code=0, duration_seconds=0.5
        )
        assert out.success
        assert out.exit_code == 0

    def test_test_output_structure(self) -> None:
        out = TestOutput(
            success=True, total=10, passed=9, failed=1, skipped=0, duration_seconds=2.0
        )
        assert out.passed == 9
        assert out.success  # success=True was explicitly set
        out2 = TestOutput(success=False, total=5, passed=3, failed=2)
        assert not out2.success

    def test_security_veto_healed_on_retry(self) -> None:
        """Verify that when security critic approves on attempt 2, the historical veto is cleared."""
        task = Task(title="Retry healing", description="Testing self-healing loop")
        # Attempt 1: Rejection
        task.reviews = [
            CriticReview(
                critic_role="architecture", decision=ReviewDecision.APPROVE, production_ready=True
            ),
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.REJECT,
                production_ready=False,
                fatal_flaw="command injection",
            ),
        ]
        assert task.is_security_vetoed()
        assert not task.is_approved()

        # Attempt 2: Security critic approves updated code
        task.reviews.append(
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.APPROVE,
                production_ready=True,
                score=95,
            )
        )
        assert not task.is_security_vetoed()
        assert task.is_approved()
        assert len(task.rejection_reasons()) == 0

    def test_get_file_map_direct_generated_files(self) -> None:
        task = Task(title="T", description="D", target_files=["a.py", "b.py"])
        task.generated_files = {"a.py": "x = 1"}
        file_map = task.get_file_map()
        assert file_map == {"a.py": "x = 1", "b.py": ""}

    def test_get_file_map_from_metadata(self) -> None:
        task = Task(title="T", description="D", target_files=["pkg/mod.py"])
        task.metadata["generated_files"] = {"pkg/mod.py": "val = 42"}
        file_map = task.get_file_map()
        assert file_map == {"pkg/mod.py": "val = 42"}
        assert task.generated_files == {"pkg/mod.py": "val = 42"}

    def test_get_file_map_multi_file_markers(self) -> None:
        task = Task(title="T", description="D", target_files=["f1.py", "f2.py"])
        task.generated_code = (
            "# FILE: f1.py\ndef f1(): return 1\n# FILE: f2.py\ndef f2(): return 2\n"
        )
        file_map = task.get_file_map()
        assert "def f1(): return 1" in file_map["f1.py"]
        assert "def f2(): return 2" in file_map["f2.py"]

    def test_get_file_map_unmarked_multi_target(self) -> None:
        task = Task(title="T", description="D", target_files=["first.py", "second.py"])
        task.generated_code = "code for first"
        file_map = task.get_file_map()
        assert file_map["first.py"] == "code for first"
        assert file_map["second.py"] == ""

    def test_is_approved_single_critic(self) -> None:
        """Verify that a single critic approving satisfies quorum."""
        task = Task(title="Single critic approve", description="D")
        task.reviews = [
            CriticReview(
                critic_role="security", decision=ReviewDecision.APPROVE, production_ready=True
            )
        ]
        assert task.is_approved()

    def test_is_not_approved_single_critic_rejection(self) -> None:
        """Verify that a single critic rejecting fails quorum."""
        task = Task(title="Single critic reject", description="D")
        task.reviews = [
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.REJECT,
                production_ready=False,
                fatal_flaw="SQL injection",
            )
        ]
        assert not task.is_approved()

    def test_is_not_approved_even_critic_tie(self) -> None:
        """Verify that ties on even critic counts (2, 4, 8) fail quorum."""
        # 2 critics tie (1/2)
        t2 = Task(title="2 critics tie", description="D")
        t2.reviews = [
            CriticReview(
                critic_role="architecture", decision=ReviewDecision.APPROVE, production_ready=True
            ),
            CriticReview(
                critic_role="performance", decision=ReviewDecision.REJECT, production_ready=False
            ),
        ]
        assert not t2.is_approved()

        # 4 critics tie (2/4)
        t4 = Task(title="4 critics tie", description="D")
        t4.reviews = [
            CriticReview(critic_role="c1", decision=ReviewDecision.APPROVE, production_ready=True),
            CriticReview(critic_role="c2", decision=ReviewDecision.APPROVE, production_ready=True),
            CriticReview(critic_role="c3", decision=ReviewDecision.REJECT, production_ready=False),
            CriticReview(critic_role="c4", decision=ReviewDecision.REJECT, production_ready=False),
        ]
        assert not t4.is_approved()

        # 8 critics tie (4/8)
        t8 = Task(title="8 critics tie", description="D")
        roles = [
            "architecture",
            "performance",
            "security",
            "testing",
            "reliability",
            "maintainability",
            "documentation",
            "style",
        ]
        t8.reviews = [
            CriticReview(
                critic_role=roles[i],
                decision=ReviewDecision.APPROVE if i < 4 else ReviewDecision.REJECT,
                production_ready=(i < 4),
            )
            for i in range(8)
        ]
        assert not t8.is_approved()

    def test_is_approved_strict_majority_even_critics(self) -> None:
        """Verify that strict majority (> 50%) approves on even panels."""
        # 4 critics: 3/4 approve
        t4 = Task(title="4 critics 3/4", description="D")
        t4.reviews = [
            CriticReview(critic_role="c1", decision=ReviewDecision.APPROVE, production_ready=True),
            CriticReview(critic_role="c2", decision=ReviewDecision.APPROVE, production_ready=True),
            CriticReview(critic_role="c3", decision=ReviewDecision.APPROVE, production_ready=True),
            CriticReview(critic_role="c4", decision=ReviewDecision.REJECT, production_ready=False),
        ]
        assert t4.is_approved()

        # 8 critics: 5/8 approve
        t8 = Task(title="8 critics 5/8", description="D")
        roles = [
            "architecture",
            "performance",
            "security",
            "testing",
            "reliability",
            "maintainability",
            "documentation",
            "style",
        ]
        t8.reviews = [
            CriticReview(
                critic_role=roles[i],
                decision=ReviewDecision.APPROVE if i < 5 else ReviewDecision.REJECT,
                production_ready=(i < 5),
            )
            for i in range(8)
        ]
        assert t8.is_approved()

    def test_is_approved_empty_reviews(self) -> None:
        """Verify that an empty reviews list returns False."""
        task = Task(title="Empty reviews", description="D")
        task.reviews = []
        assert not task.is_approved()

    def test_critic_review_deduplication(self) -> None:
        """Verify that latest review per critic role overrides previous review in quorum."""
        task = Task(title="Deduplication", description="D")
        # Critic initially rejects
        task.reviews = [
            CriticReview(
                critic_role="architecture",
                decision=ReviewDecision.REJECT,
                production_ready=False,
                fatal_flaw="bad design",
            ),
        ]
        assert not task.is_approved()
        assert len(task.rejection_reasons()) == 1

        # Same critic now approves on revision
        task.reviews.append(
            CriticReview(
                critic_role="architecture", decision=ReviewDecision.APPROVE, production_ready=True
            )
        )
        assert task.is_approved()
        assert len(task.rejection_reasons()) == 0

    def test_rejection_reasons_includes_test_failure_when_some_passed(self) -> None:
        """Verify test failure is extracted when some tests passed (passed > 0, success=False)."""
        task = Task(title="Test failure with partial passes", description="D")
        task.test_output = TestOutput(
            success=False,
            total=10,
            passed=9,
            failed=1,
            stdout="FAILED test_edge_case - AssertionError: value != expected",
        )
        reasons = task.rejection_reasons()
        assert any("[TestFailure]" in r and "test_edge_case" in r for r in reasons)

    def test_rejection_reasons_includes_test_failure_when_zero_passed(self) -> None:
        """Verify test failure is extracted when zero tests passed (passed=0, success=False)."""
        task = Task(title="Test failure zero passed", description="D")
        task.test_output = TestOutput(
            success=False,
            total=1,
            passed=0,
            failed=1,
            stdout="FAILED test_main - RuntimeError: boom",
        )
        reasons = task.rejection_reasons()
        assert any("[TestFailure]" in r and "test_main" in r for r in reasons)

    def test_rejection_reasons_clean_test_run(self) -> None:
        """Verify that a successful test run does not append a TestFailure reason."""
        task = Task(title="Clean test run", description="D")
        task.test_output = TestOutput(
            success=True,
            total=5,
            passed=5,
            failed=0,
            stdout="5 passed in 0.1s",
        )
        assert not any("[TestFailure]" in r for r in task.rejection_reasons())

    def test_rejection_reasons_test_output_stderr_fallback(self) -> None:
        """Verify test failure is extracted from stderr when stdout is empty."""
        task = Task(title="Test timeout", description="D")
        task.test_output = TestOutput(
            success=False,
            total=0,
            passed=0,
            failed=0,
            stdout="",
            stderr="Test run timed out after 120s",
        )
        reasons = task.rejection_reasons()
        assert any("[TestFailure]" in r and "Test run timed out after 120s" in r for r in reasons)

    def test_rejection_reasons_compiler_error(self) -> None:
        """Verify compiler error is extracted when compilation fails."""
        task = Task(title="Compiler error test", description="D")
        task.compiler_output = CompilerOutput(
            success=False,
            stderr="SyntaxError: unexpected EOF while parsing",
            exit_code=1,
        )
        reasons = task.rejection_reasons()
        assert any("[CompilerError]" in r and "SyntaxError" in r for r in reasons)
