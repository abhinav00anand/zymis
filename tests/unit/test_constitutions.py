"""
Unit tests for the Model Awareness & Engineering Constitutions subsystem.
"""

from __future__ import annotations

import pytest

from aiswarm.constitution import (
    ALL_CONSTITUTIONS,
    ConstitutionDomain,
    ConstitutionManager,
    constitution_manager,
)


def test_constitution_domains_and_rules_exist() -> None:
    assert len(ALL_CONSTITUTIONS) >= 6
    assert ConstitutionDomain.OPERATIONAL_WORKFLOW in ALL_CONSTITUTIONS
    assert ConstitutionDomain.CORE_ENGINEERING in ALL_CONSTITUTIONS
    assert ConstitutionDomain.SECURITY in ALL_CONSTITUTIONS
    assert ConstitutionDomain.WEBSITE_GENERATION in ALL_CONSTITUTIONS
    assert ConstitutionDomain.SYSTEM_ARCHITECTURE in ALL_CONSTITUTIONS
    assert ConstitutionDomain.REFACTORING in ALL_CONSTITUTIONS

    # Verify operational workflow rules (Navigation Hierarchy, Edit Safety Loop, Server Hygiene, Browser Verification)
    ops_rules = ALL_CONSTITUTIONS[ConstitutionDomain.OPERATIONAL_WORKFLOW]
    ops_titles = [r.title for r in ops_rules]
    assert "Navigation Hierarchy" in ops_titles
    assert "Edit Safety Loop" in ops_titles
    assert "Server Hygiene & Background Management" in ops_titles
    assert "Browser & Visual Verification" in ops_titles

    ops_mandates = " ".join([r.mandate for r in ops_rules])
    assert "get_file_outline" in ops_mandates
    assert "go_to_definition" in ops_mandates
    assert "create_checkpoint" in ops_mandates
    assert "validate_syntax" in ops_mandates
    assert "start_background_process" in ops_mandates
    assert "kill_process" in ops_mandates
    assert "browser_navigate" in ops_mandates
    assert "take_screenshot" in ops_mandates


def test_constitution_manager_auto_detect() -> None:
    mgr = ConstitutionManager()

    # Normal code task
    domains = mgr.auto_detect_domains("Fix bug in calculation")
    assert ConstitutionDomain.OPERATIONAL_WORKFLOW in domains
    assert ConstitutionDomain.CORE_ENGINEERING in domains
    assert ConstitutionDomain.SECURITY in domains
    assert ConstitutionDomain.WEBSITE_GENERATION not in domains

    # Website task
    web_domains = mgr.auto_detect_domains("Design a sleek landing page with Tailwind and React")
    assert ConstitutionDomain.WEBSITE_GENERATION in web_domains
    assert ConstitutionDomain.OPERATIONAL_WORKFLOW in web_domains
    assert ConstitutionDomain.CORE_ENGINEERING in web_domains

    # Refactor task
    refactor_domains = mgr.auto_detect_domains("Refactor database schema and cleanup legacy imports")
    assert ConstitutionDomain.REFACTORING in refactor_domains
    assert ConstitutionDomain.SYSTEM_ARCHITECTURE in refactor_domains


def test_constitution_prompt_rendering() -> None:
    mgr = ConstitutionManager()
    prompt = mgr.render_prompt("build an e-commerce website landing page")
    assert "ENGINEERING & MODEL CONSTITUTIONS" in prompt
    assert "CONSTITUTION: OPERATIONAL WORKFLOW" in prompt
    assert "OPS-01-NAVIGATION-HIERARCHY" in prompt
    assert "OPS-02-EDIT-SAFETY-LOOP" in prompt
    assert "OPS-03-SERVER-HYGIENE" in prompt
    assert "OPS-04-BROWSER-VERIFICATION" in prompt
    assert "CONSTITUTION: WEBSITE GENERATION" in prompt
    assert "WEB-01-DISTINCT-IDENTITY" in prompt
    assert "ENG-01-MINIMAL-DIFFS" in prompt
    assert "SEC-01-ZERO-SECRET-LEAKS" in prompt
