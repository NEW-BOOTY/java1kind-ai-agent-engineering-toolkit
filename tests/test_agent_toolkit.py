"""
Copyright © 2026 Devin B. Royal. All Rights Reserved.

Tests for J1K-AET-011 — AI Agent Engineering Toolkit
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "core"))

from agent_toolkit import (
    AgentExecutor,
    AgentStore,
    ToolRegistry,
    WorkflowDesigner,
    MultiAgentOrchestrator,
    MockLLMProvider,
    AgentStatus,
    ApprovalDecision,
    StepType,
)

import pytest


@pytest.fixture
def executor():
    store = AgentStore()
    tools = ToolRegistry()
    llm = MockLLMProvider()
    return AgentExecutor(store=store, tool_registry=tools, llm_provider=llm)


@pytest.fixture
def simple_workflow():
    return (
        WorkflowDesigner("Simple Workflow", "A basic test workflow")
        .add_llm_prompt("Ask LLM", "What is 2+2?")
        .add_transform("Transform result")
        .build()
    )


# ---------------------------------------------------------------------------
# Agent registration
# ---------------------------------------------------------------------------

def test_register_agent(executor):
    agent = executor.register_agent("TestAgent", "A test agent")
    assert agent.agent_id.startswith("agent_")
    assert agent.name == "TestAgent"
    assert agent.provider == "mock"


def test_get_agent(executor):
    agent = executor.register_agent("GetAgent")
    found = executor.get_agent(agent.agent_id)
    assert found is not None
    assert found.name == "GetAgent"


def test_get_nonexistent_agent(executor):
    assert executor.get_agent("agent_ghost") is None


# ---------------------------------------------------------------------------
# Workflow designer
# ---------------------------------------------------------------------------

def test_workflow_designer_builds_workflow():
    wf = (
        WorkflowDesigner("My Workflow", "Description")
        .add_llm_prompt("Step 1", "Hello!")
        .add_tool_call("Step 2", "search", {"query": "test"})
        .build()
    )
    assert wf.workflow_id.startswith("wf_")
    assert wf.name == "My Workflow"
    assert len(wf.steps) == 2


def test_workflow_step_types():
    wf = (
        WorkflowDesigner("Types")
        .add_llm_prompt("LLM", "prompt")
        .add_tool_call("Tool", "my_tool", {})
        .add_human_approval("Approve", "Please review")
        .add_condition("Branch", "x > 0", "step_1", "step_2")
        .build()
    )
    types = [s.step_type for s in wf.steps]
    assert StepType.LLM_PROMPT in types
    assert StepType.TOOL_CALL in types
    assert StepType.HUMAN_APPROVAL in types
    assert StepType.CONDITION in types


def test_workflow_to_dict():
    wf = WorkflowDesigner("Dict Test").add_llm_prompt("S1", "p").build()
    d = wf.to_dict()
    assert d["name"] == "Dict Test"
    assert d["step_count"] == 1


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

def test_register_and_call_tool(executor):
    executor.tools.register("add", lambda a, b: a + b)
    result = executor.tools.call("add", a=3, b=4)
    assert result == 7


def test_call_unregistered_tool(executor):
    with pytest.raises(KeyError, match="not registered"):
        executor.tools.call("ghost_tool")


def test_has_tool(executor):
    executor.tools.register("existing", lambda: True)
    assert executor.tools.has_tool("existing") is True
    assert executor.tools.has_tool("missing") is False


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def test_run_simple_workflow(executor):
    agent = executor.register_agent("Runner")
    wf = WorkflowDesigner("Run WF").add_llm_prompt("Ask", "Hello").build()
    executor.register_workflow(wf)
    run = executor.start_run(agent.agent_id, wf.workflow_id)
    assert run.status == AgentStatus.COMPLETED
    assert "step_1" in run.steps_completed


def test_run_with_tool_call(executor):
    executor.tools.register("greet", lambda name: f"Hello, {name}!")
    agent = executor.register_agent("ToolRunner")
    wf = (
        WorkflowDesigner("Tool WF")
        .add_tool_call("Greet", "greet", {"name": "World"})
        .build()
    )
    executor.register_workflow(wf)
    run = executor.start_run(agent.agent_id, wf.workflow_id)
    assert run.status == AgentStatus.COMPLETED
    assert run.output_data.get("tool_result") == "Hello, World!"


def test_run_nonexistent_agent(executor):
    wf = WorkflowDesigner("WF").add_llm_prompt("S", "p").build()
    executor.register_workflow(wf)
    with pytest.raises(ValueError, match="Agent not found"):
        executor.start_run("agent_bad", wf.workflow_id)


def test_run_nonexistent_workflow(executor):
    agent = executor.register_agent("A")
    with pytest.raises(ValueError, match="Workflow not found"):
        executor.start_run(agent.agent_id, "wf_bad")


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def test_checkpoints_created_per_step(executor):
    agent = executor.register_agent("CPAgent")
    wf = (
        WorkflowDesigner("CP WF")
        .add_llm_prompt("S1", "p1")
        .add_llm_prompt("S2", "p2")
        .build()
    )
    executor.register_workflow(wf)
    run = executor.start_run(agent.agent_id, wf.workflow_id)
    checkpoints = executor.get_checkpoints(run.run_id)
    assert len(checkpoints) == 2  # one per step


def test_resume_from_checkpoint(executor):
    agent = executor.register_agent("ResumeAgent")
    wf = WorkflowDesigner("Resume WF").add_llm_prompt("S1", "p").build()
    executor.register_workflow(wf)
    run = executor.start_run(agent.agent_id, wf.workflow_id)
    checkpoints = executor.get_checkpoints(run.run_id)
    assert len(checkpoints) >= 1
    resumed = executor.resume_from_checkpoint(run.run_id, checkpoints[0].checkpoint_id)
    # Resume actually re-executes from the checkpoint, so the 1-step
    # workflow completes (the old code only flipped status to RUNNING).
    assert resumed.status == AgentStatus.COMPLETED
    assert resumed.steps_completed == ["step_1"]


# ---------------------------------------------------------------------------
# Human approval gates
# ---------------------------------------------------------------------------

def test_human_approval_pauses_run(executor):
    agent = executor.register_agent("ApprovalAgent")
    wf = (
        WorkflowDesigner("Approval WF")
        .add_llm_prompt("S1", "prepare")
        .add_human_approval("Review", "Please approve this action")
        .add_llm_prompt("S3", "post-approval")
        .build()
    )
    executor.register_workflow(wf)
    run = executor.start_run(agent.agent_id, wf.workflow_id)
    assert run.status == AgentStatus.WAITING_APPROVAL


def test_pending_approvals_listed(executor):
    agent = executor.register_agent("PendingAgent")
    wf = WorkflowDesigner("PA WF").add_human_approval("Gate", "Review").build()
    executor.register_workflow(wf)
    executor.start_run(agent.agent_id, wf.workflow_id)
    pending = executor.pending_approvals()
    assert len(pending) >= 1


def test_approve_decision(executor):
    agent = executor.register_agent("ApproveAgent")
    wf = WorkflowDesigner("AW").add_human_approval("Gate", "Review me").build()
    executor.register_workflow(wf)
    executor.start_run(agent.agent_id, wf.workflow_id)
    pending = executor.pending_approvals()
    approved = executor.approve(pending[0].approval_id, decided_by="manager")
    assert approved.decision == ApprovalDecision.APPROVED
    assert approved.decided_by == "manager"


def test_reject_decision(executor):
    agent = executor.register_agent("RejectAgent")
    wf = WorkflowDesigner("RW").add_human_approval("Gate", "Review").build()
    executor.register_workflow(wf)
    run = executor.start_run(agent.agent_id, wf.workflow_id)
    pending = executor.pending_approvals()
    rejected = executor.reject(pending[0].approval_id, reason="Not safe", decided_by="manager")
    assert rejected.decision == ApprovalDecision.REJECTED
    # Run should be marked failed
    updated_run = executor.store.get_run(run.run_id)
    assert updated_run.status == AgentStatus.FAILED


def test_approve_nonexistent(executor):
    with pytest.raises(ValueError, match="Approval not found"):
        executor.approve("apr_ghost")


# ---------------------------------------------------------------------------
# Multi-agent orchestrator
# ---------------------------------------------------------------------------

def test_pipeline_runs_in_sequence(executor):
    orchestrator = MultiAgentOrchestrator(executor)

    a1 = executor.register_agent("Agent1")
    wf1 = WorkflowDesigner("WF1").add_llm_prompt("S1", "p1").build()
    executor.register_workflow(wf1)

    a2 = executor.register_agent("Agent2")
    wf2 = WorkflowDesigner("WF2").add_llm_prompt("S2", "p2").build()
    executor.register_workflow(wf2)

    runs = orchestrator.run_pipeline(
        [(a1.agent_id, wf1.workflow_id), (a2.agent_id, wf2.workflow_id)],
        initial_input={"seed": "test"},
    )
    assert len(runs) == 2
    for run in runs:
        assert run.status == AgentStatus.COMPLETED


def test_pipeline_stops_on_failure(executor):
    orchestrator = MultiAgentOrchestrator(executor)

    def boom_tool():
        raise RuntimeError("boom")

    executor.tools.register("boom_tool", boom_tool)
    # Agent with bad workflow
    a1 = executor.register_agent("FailAgent")
    wf1 = WorkflowDesigner("FailWF").add_tool_call("BadTool", "boom_tool", {}).build()
    executor.register_workflow(wf1)

    a2 = executor.register_agent("NextAgent")
    wf2 = WorkflowDesigner("WF2").add_llm_prompt("S", "p").build()
    executor.register_workflow(wf2)

    runs = orchestrator.run_pipeline(
        [(a1.agent_id, wf1.workflow_id), (a2.agent_id, wf2.workflow_id)],
    )
    assert runs[0].status == AgentStatus.FAILED
    assert len(runs) == 1  # pipeline stopped


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------

def test_run_summary(executor):
    agent = executor.register_agent("SummaryAgent")
    wf = WorkflowDesigner("SW").add_llm_prompt("S", "p").build()
    executor.register_workflow(wf)
    executor.start_run(agent.agent_id, wf.workflow_id)
    summary = executor.run_summary(agent.agent_id)
    assert summary["total_runs"] == 1
    assert AgentStatus.COMPLETED in summary["by_status"]

# ---------------------------------------------------------------------------
# Regression: approval resume, condition branching, honest failures
# ---------------------------------------------------------------------------

def test_approve_resumes_remaining_steps(executor):
    agent = executor.register_agent("ResumeGateAgent")
    wf = (WorkflowDesigner("Gate WF")
          .add_llm_prompt("S1", "prepare")
          .add_human_approval("Review", "approve me")
          .add_transform("Finish", {"set": {"done": True}})
          .build())
    executor.register_workflow(wf)
    run = executor.start_run(agent.agent_id, wf.workflow_id)
    assert run.status == AgentStatus.WAITING_APPROVAL
    executor.approve(executor.pending_approvals()[0].approval_id)
    updated = executor.store.get_run(run.run_id)
    assert updated.status == AgentStatus.COMPLETED
    assert updated.output_data.get("done") is True


def test_condition_branches(executor):
    agent = executor.register_agent("BranchAgent")
    wf = (WorkflowDesigner("Branch WF")
          .add_condition("Check", "x > 0", "step_2", "step_3")
          .add_transform("Positive", {"set": {"sign": "positive"}})
          .add_transform("Negative", {"set": {"sign": "negative"}})
          .build())
    executor.register_workflow(wf)
    run = executor.start_run(agent.agent_id, wf.workflow_id, input_data={"x": -1})
    assert run.status == AgentStatus.COMPLETED
    assert run.output_data.get("sign") == "negative"
    assert "step_2" not in run.steps_completed


def test_unregistered_tool_fails_run(executor):
    agent = executor.register_agent("ToolAgent")
    wf = WorkflowDesigner("Tool WF").add_tool_call("Call", "nope", {}).build()
    executor.register_workflow(wf)
    run = executor.start_run(agent.agent_id, wf.workflow_id)
    assert run.status == AgentStatus.FAILED


def test_checkpoint_from_other_run_rejected(executor):
    agent = executor.register_agent("CpAgent")
    wf = WorkflowDesigner("Cp WF").add_llm_prompt("S1", "p").build()
    executor.register_workflow(wf)
    run_a = executor.start_run(agent.agent_id, wf.workflow_id)
    run_b = executor.start_run(agent.agent_id, wf.workflow_id)
    cp_a = executor.get_checkpoints(run_a.run_id)[0]
    with pytest.raises(ValueError, match="does not belong"):
        executor.resume_from_checkpoint(run_b.run_id, cp_a.checkpoint_id)

# Copyright © 2026 Devin B. Royal. All Rights Reserved.
