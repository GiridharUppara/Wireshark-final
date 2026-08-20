"""
test_agent.py — Unit tests for the agentic AI workflow.
"""

import pytest


class TestAgentTools:
    def test_tool_classify_image(self):
        from health_ai.backend.agent import tool_classify_image
        result = {"predicted_class": "mel", "confidence": 0.85, "top3": [{"class": "mel", "probability": 0.85}]}
        out = tool_classify_image(result)
        assert out["predicted_class"] == "mel"
        assert out["confidence"] == 0.85

    def test_tool_get_class_info_known(self):
        from health_ai.backend.agent import tool_get_class_info
        info = tool_get_class_info("mel")
        assert info["risk_level"] == "Critical"
        assert "ICD" in info.get("icd10", "C43") or info["icd10"] == "C43"

    def test_tool_get_class_info_unknown(self):
        from health_ai.backend.agent import tool_get_class_info
        info = tool_get_class_info("unknown_class")
        assert "risk_level" in info

    def test_tool_assess_risk_critical(self):
        from health_ai.backend.agent import tool_assess_risk
        risk = tool_assess_risk("mel", 0.9)
        assert risk["risk_level"] == "Critical"
        assert risk["seek_care"] is True
        assert risk["urgency_score"] >= 4

    def test_tool_assess_risk_low_confidence(self):
        from health_ai.backend.agent import tool_assess_risk
        risk = tool_assess_risk("mel", 0.2)
        # Score should be reduced for low confidence
        assert risk["urgency_score"] < 5

    def test_tool_assess_risk_benign(self):
        from health_ai.backend.agent import tool_assess_risk
        risk = tool_assess_risk("nv", 0.9)
        assert risk["seek_care"] is False

    def test_tool_generate_report_keys(self):
        from health_ai.backend.agent import tool_generate_report, tool_get_class_info, tool_assess_risk
        cls = {"predicted_class": "bcc", "confidence": 0.7, "top3": []}
        info = tool_get_class_info("bcc")
        risk = tool_assess_risk("bcc", 0.7)
        report = tool_generate_report(cls, info, risk)
        for key in ("title", "predicted_condition", "risk_level", "recommendation", "disclaimer"):
            assert key in report


class TestDeterministicAgent:
    def test_run_returns_4_steps(self):
        from health_ai.backend.agent import run_deterministic_agent
        result = run_deterministic_agent({"predicted_class": "nv", "confidence": 0.8, "top3": []})
        assert len(result.steps) == 4

    def test_run_all_tool_names_present(self):
        from health_ai.backend.agent import run_deterministic_agent
        result = run_deterministic_agent({"predicted_class": "mel", "confidence": 0.95, "top3": []})
        tools = [s.tool for s in result.steps]
        assert "classify_image" in tools
        assert "get_class_info" in tools
        assert "assess_risk" in tools
        assert "generate_report" in tools

    def test_run_report_has_disclaimer(self):
        from health_ai.backend.agent import run_deterministic_agent
        result = run_deterministic_agent({"predicted_class": "bkl", "confidence": 0.6, "top3": []})
        assert "disclaimer" in result.report
        assert len(result.report["disclaimer"]) > 10

    def test_run_total_ms_positive(self):
        from health_ai.backend.agent import run_deterministic_agent
        result = run_deterministic_agent({"predicted_class": "df", "confidence": 0.5, "top3": []})
        assert result.total_ms > 0

    def test_run_agent_no_llm(self):
        from health_ai.backend.agent import run_agent
        result = run_agent({"predicted_class": "nv", "confidence": 0.75, "top3": []}, settings=None)
        assert result.report is not None
        assert result.used_llm is False

    @pytest.mark.parametrize("cls", ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"])
    def test_run_all_classes(self, cls):
        from health_ai.backend.agent import run_deterministic_agent
        result = run_deterministic_agent({"predicted_class": cls, "confidence": 0.7, "top3": []})
        assert result.report["predicted_condition"]
