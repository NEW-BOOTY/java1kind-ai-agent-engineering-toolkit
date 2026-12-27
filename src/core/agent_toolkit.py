"""
Copyright © 2026 Devin B. Royal. All Rights Reserved.

J1K-AET-011 — AI Agent Engineering Toolkit
Core Engine: Agent configuration, workflow designer, multi-agent orchestration,
durable checkpoints, and human-approval gates.

AI DISCLOSURE: The bundled provider is an offline mock that echoes prompt
length — it is NOT a real LLM. No OpenAI/Anthropic/Ollama client ships in
this package; connect a real provider by passing your own object with a
complete(prompt, system) method to AgentExecutor. AgentStore is in-memory:
runs, checkpoints, and approvals do not survive a process restart.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class AgentStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"


class StepType(str, Enum):
    TOOL_CALL = "tool_call"
    LLM_PROMPT = "llm_prompt"
    HUMAN_APPROVAL = "human_approval"
    CONDITION = "condition"
    SUBAGENT = "subagent"
    TRANSFORM = "transform"


class ApprovalDecision(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    PENDING = "pending"


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    agent_id: str
    name: str
    description: str = ""
    provider: str = "mock"       # mock | openai | anthropic | ollama
    model: str = "mock-model"
    system_prompt: str = "You are a helpful assistant."
    max_iterations: int = 10
    tools: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WorkflowStep:
    step_id: str
    step_type: str
    name: str
    config: Dict[str, Any] = field(default_factory=dict)
    next_step_id: Optional[str] = None
    on_failure: Optional[str] = None   # step_id to jump to on failure

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Workflow:
    workflow_id: str
    name: str
    description: str = ""
    steps: List[WorkflowStep] = field(default_factory=list)
    created_at: int = field(default_factory=lambda: int(time.time()))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "name": self.name,
            "description": self.description,
            "step_count": len(self.steps),
            "steps": [s.to_dict() for s in self.steps],
            "created_at": self.created_at,
        }


@dataclass
class Checkpoint:
    checkpoint_id: str
    run_id: str
    agent_id: str
    workflow_id: str
    current_step_id: str
    state: Dict[str, Any]
    created_at: int = field(default_factory=lambda: int(time.time()))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ApprovalRequest:
    approval_id: str
    run_id: str
    step_id: str
    description: str
    context: Dict[str, Any]
    decision: str = ApprovalDecision.PENDING
    decided_at: Optional[int] = None
    decided_by: Optional[str] = None
    rejection_reason: Optional[str] = None
    created_at: int = field(default_factory=lambda: int(time.time()))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentRun:
    run_id: str
    agent_id: str
    workflow_id: str
    status: str = AgentStatus.IDLE
    input_data: Dict[str, Any] = field(default_factory=dict)
    output_data: Dict[str, Any] = field(default_factory=dict)
    steps_completed: List[str] = field(default_factory=list)
    checkpoints: List[str] = field(default_factory=list)   # checkpoint IDs
    error: Optional[str] = None
    started_at: Optional[int] = None
    completed_at: Optional[int] = None
    created_at: int = field(default_factory=lambda: int(time.time()))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

class ToolRegistry:
    """Registry for agent-callable tools (functions)."""

    def __init__(self) -> None:
        self._tools: Dict[str, Callable] = {}
        self._schemas: Dict[str, Dict[str, Any]] = {}

    def register(self, name: str, func: Callable, schema: Optional[Dict[str, Any]] = None) -> None:
        self._tools[name] = func
        self._schemas[name] = schema or {"name": name, "description": ""}

    def call(self, tool_name: str, **kwargs: Any) -> Any:
        if tool_name not in self._tools:
            raise KeyError(f"Tool not registered: {tool_name}")
        return self._tools[tool_name](**kwargs)

    def list_tools(self) -> List[Dict[str, Any]]:
        return list(self._schemas.values())

    def has_tool(self, name: str) -> bool:
        return name in self._tools


# ---------------------------------------------------------------------------
# In-memory store
# ---------------------------------------------------------------------------

class AgentStore:
    def __init__(self) -> None:
        self._agents: Dict[str, AgentConfig] = {}
        self._workflows: Dict[str, Workflow] = {}
        self._runs: Dict[str, AgentRun] = {}
        self._checkpoints: Dict[str, Checkpoint] = {}
        self._approvals: Dict[str, ApprovalRequest] = {}

    # Agents ----------------------------------------------------------------
    def save_agent(self, agent: AgentConfig) -> None:
        self._agents[agent.agent_id] = agent

    def get_agent(self, agent_id: str) -> Optional[AgentConfig]:
        return self._agents.get(agent_id)

    def list_agents(self) -> List[AgentConfig]:
        return list(self._agents.values())

    # Workflows -------------------------------------------------------------
    def save_workflow(self, wf: Workflow) -> None:
        self._workflows[wf.workflow_id] = wf

    def get_workflow(self, workflow_id: str) -> Optional[Workflow]:
        return self._workflows.get(workflow_id)

    def list_workflows(self) -> List[Workflow]:
        return list(self._workflows.values())

    # Runs ------------------------------------------------------------------
    def save_run(self, run: AgentRun) -> None:
        self._runs[run.run_id] = run

    def get_run(self, run_id: str) -> Optional[AgentRun]:
        return self._runs.get(run_id)

    def runs_for_agent(self, agent_id: str) -> List[AgentRun]:
        return [r for r in self._runs.values() if r.agent_id == agent_id]

    # Checkpoints -----------------------------------------------------------
    def save_checkpoint(self, cp: Checkpoint) -> None:
        self._checkpoints[cp.checkpoint_id] = cp

    def get_checkpoint(self, checkpoint_id: str) -> Optional[Checkpoint]:
        return self._checkpoints.get(checkpoint_id)

    def checkpoints_for_run(self, run_id: str) -> List[Checkpoint]:
        return [c for c in self._checkpoints.values() if c.run_id == run_id]

    # Approvals -------------------------------------------------------------
    def save_approval(self, ap: ApprovalRequest) -> None:
        self._approvals[ap.approval_id] = ap

    def get_approval(self, approval_id: str) -> Optional[ApprovalRequest]:
        return self._approvals.get(approval_id)

    def pending_approvals(self) -> List[ApprovalRequest]:
        return [a for a in self._approvals.values() if a.decision == ApprovalDecision.PENDING]

    def approvals_for_run(self, run_id: str) -> List[ApprovalRequest]:
        return [a for a in self._approvals.values() if a.run_id == run_id]


# ---------------------------------------------------------------------------
# Mock LLM Provider
# ---------------------------------------------------------------------------

class MockLLMProvider:
    """Offline mock LLM provider — no credentials required."""

    def complete(self, prompt: str, system: str = "") -> str:
        return f"[MOCK RESPONSE] Received prompt of length {len(prompt)}."

    def name(self) -> str:
        return "mock"


# ---------------------------------------------------------------------------
# Workflow Designer
# ---------------------------------------------------------------------------

class WorkflowDesigner:
    """Fluent builder for constructing agent workflows."""

    def __init__(self, name: str, description: str = "") -> None:
        self._workflow = Workflow(
            workflow_id=f"wf_{uuid.uuid4().hex[:12]}",
            name=name,
            description=description,
        )

    def add_step(
        self,
        step_type: str,
        name: str,
        config: Optional[Dict[str, Any]] = None,
        next_step_id: Optional[str] = None,
        on_failure: Optional[str] = None,
    ) -> "WorkflowDesigner":
        step = WorkflowStep(
            step_id=f"step_{len(self._workflow.steps) + 1}",
            step_type=step_type,
            name=name,
            config=config or {},
            next_step_id=next_step_id,
            on_failure=on_failure,
        )
        self._workflow.steps.append(step)
        return self

    def add_tool_call(self, name: str, tool: str, args: Dict[str, Any]) -> "WorkflowDesigner":
        return self.add_step(StepType.TOOL_CALL, name, {"tool": tool, "args": args})

    def add_llm_prompt(self, name: str, prompt: str) -> "WorkflowDesigner":
        return self.add_step(StepType.LLM_PROMPT, name, {"prompt": prompt})

    def add_human_approval(self, name: str, description: str) -> "WorkflowDesigner":
        return self.add_step(StepType.HUMAN_APPROVAL, name, {"description": description})

    def add_transform(self, name: str, config: Optional[Dict[str, Any]] = None) -> "WorkflowDesigner":
        return self.add_step(StepType.TRANSFORM, name, config or {})

    def add_condition(self, name: str, expression: str, true_next: str, false_next: str) -> "WorkflowDesigner":
        return self.add_step(StepType.CONDITION, name, {
            "expression": expression,
            "true_next": true_next,
            "false_next": false_next,
        })

    def build(self) -> Workflow:
        return self._workflow


# ---------------------------------------------------------------------------
# Agent Executor
# ---------------------------------------------------------------------------

class AgentExecutor:
    """
    Executes agent workflows step-by-step with durable checkpoints and
    human-approval gates.
    """

    def __init__(
        self,
        store: Optional[AgentStore] = None,
        tool_registry: Optional[ToolRegistry] = None,
        llm_provider: Optional[MockLLMProvider] = None,
    ) -> None:
        self.store = store or AgentStore()
        self.tools = tool_registry or ToolRegistry()
        self.llm = llm_provider or MockLLMProvider()

    # Agent management ------------------------------------------------------

    def register_agent(
        self,
        name: str,
        description: str = "",
        provider: str = "mock",
        model: str = "mock-model",
        system_prompt: str = "You are a helpful assistant.",
        max_iterations: int = 10,
        tools: Optional[List[str]] = None,
    ) -> AgentConfig:
        agent = AgentConfig(
            agent_id=f"agent_{uuid.uuid4().hex[:12]}",
            name=name,
            description=description,
            provider=provider,
            model=model,
            system_prompt=system_prompt,
            max_iterations=max_iterations,
            tools=tools or [],
        )
        self.store.save_agent(agent)
        return agent

    def get_agent(self, agent_id: str) -> Optional[AgentConfig]:
        return self.store.get_agent(agent_id)

    # Workflow management ---------------------------------------------------

    def register_workflow(self, workflow: Workflow) -> Workflow:
        self.store.save_workflow(workflow)
        return workflow

    def get_workflow(self, workflow_id: str) -> Optional[Workflow]:
        return self.store.get_workflow(workflow_id)

    # Execution -------------------------------------------------------------

    def start_run(
        self,
        agent_id: str,
        workflow_id: str,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> AgentRun:
        agent = self.store.get_agent(agent_id)
        if not agent:
            raise ValueError(f"Agent not found: {agent_id}")
        workflow = self.store.get_workflow(workflow_id)
        if not workflow:
            raise ValueError(f"Workflow not found: {workflow_id}")

        run = AgentRun(
            run_id=f"run_{uuid.uuid4().hex[:12]}",
            agent_id=agent_id,
            workflow_id=workflow_id,
            status=AgentStatus.RUNNING,
            input_data=input_data or {},
            started_at=int(time.time()),
        )
        self.store.save_run(run)
        self._execute_run(run, agent, workflow)
        return self.store.get_run(run.run_id)

    def _execute_run(self, run: AgentRun, agent: AgentConfig, workflow: Workflow,
                     start_index: int = 0) -> None:
        """Execute workflow steps from start_index, checkpointing before each
        step, pausing at approval gates, and following condition branches."""
        step_index = {s.step_id: i for i, s in enumerate(workflow.steps)}
        cap = agent.max_iterations + len(workflow.steps)
        executed = 0
        i = start_index
        run.status = AgentStatus.RUNNING
        run.completed_at = None
        while i < len(workflow.steps):
            if executed >= cap:
                run.status = AgentStatus.FAILED
                run.error = "Max iterations exceeded"
                run.completed_at = int(time.time())
                self.store.save_run(run)
                return
            step = workflow.steps[i]
            cp = Checkpoint(
                checkpoint_id=f"cp_{uuid.uuid4().hex[:12]}",
                run_id=run.run_id,
                agent_id=agent.agent_id,
                workflow_id=workflow.workflow_id,
                current_step_id=step.step_id,
                state={"input": run.input_data,
                       "output": dict(run.output_data),
                       "steps_done": list(run.steps_completed)},
            )
            self.store.save_checkpoint(cp)
            run.checkpoints.append(cp.checkpoint_id)
            try:
                result = self._execute_step(run, agent, step)
            except Exception as exc:
                if step.on_failure and step.on_failure in step_index:
                    run.output_data["last_error"] = str(exc)
                    i = step_index[step.on_failure]
                    executed += 1
                    continue
                run.status = AgentStatus.FAILED
                run.error = str(exc)
                run.completed_at = int(time.time())
                self.store.save_run(run)
                return
            if step.step_id not in run.steps_completed:
                run.steps_completed.append(step.step_id)
            next_id = None
            if isinstance(result, dict):
                next_id = result.pop("_next_step_id", None)
                run.output_data.update(result)
            executed += 1
            if step.step_type == StepType.HUMAN_APPROVAL:
                run.status = AgentStatus.WAITING_APPROVAL
                self.store.save_run(run)
                return
            i = step_index[next_id] if next_id in step_index else i + 1
        run.status = AgentStatus.COMPLETED
        run.error = None
        run.completed_at = int(time.time())
        self.store.save_run(run)

    @staticmethod
    def _eval_condition(expression: str, context: Dict[str, Any]) -> bool:
        """Safely evaluate a comparison/boolean expression over run data.
        No calls, attributes, or subscripts — names resolve from context."""
        import ast
        tree = ast.parse(expression, mode="eval")
        def ev(node):
            if isinstance(node, ast.Expression):
                return ev(node.body)
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Name):
                if node.id not in context:
                    raise ValueError(f"Unknown name in condition: {node.id}")
                return context[node.id]
            if isinstance(node, ast.BoolOp):
                vals = [ev(v) for v in node.values]
                return all(vals) if isinstance(node.op, ast.And) else any(vals)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub)):
                v = ev(node.operand)
                return (not v) if isinstance(node.op, ast.Not) else -v
            if isinstance(node, ast.Compare) and len(node.ops) == 1:
                left, right = ev(node.left), ev(node.comparators[0])
                op = node.ops[0]
                if isinstance(op, ast.Eq): return left == right
                if isinstance(op, ast.NotEq): return left != right
                if isinstance(op, ast.Lt): return left < right
                if isinstance(op, ast.LtE): return left <= right
                if isinstance(op, ast.Gt): return left > right
                if isinstance(op, ast.GtE): return left >= right
            if isinstance(node, ast.BinOp) and isinstance(
                    node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                left, right = ev(node.left), ev(node.right)
                if isinstance(node.op, ast.Add): return left + right
                if isinstance(node.op, ast.Sub): return left - right
                if isinstance(node.op, ast.Mult): return left * right
                return left / right
            raise ValueError(f"Unsupported condition syntax: {ast.dump(node)[:60]}")
        return bool(ev(tree))

    def _execute_step(
        self, run: AgentRun, agent: AgentConfig, step: WorkflowStep
    ) -> Optional[Dict[str, Any]]:
        """Execute a single step and return its output. Unknown step types
        and unregistered tools fail the run — never fake success."""
        if step.step_type == StepType.TOOL_CALL:
            tool_name = step.config.get("tool", "")
            args = step.config.get("args", {})
            if not self.tools.has_tool(tool_name):
                raise KeyError(f"Tool not registered: {tool_name}")
            return {"tool_result": self.tools.call(tool_name, **args)}

        if step.step_type == StepType.LLM_PROMPT:
            prompt = step.config.get("prompt", "")
            response = self.llm.complete(prompt, system=agent.system_prompt)
            return {"llm_response": response}

        if step.step_type == StepType.HUMAN_APPROVAL:
            approval = ApprovalRequest(
                approval_id=f"apr_{uuid.uuid4().hex[:12]}",
                run_id=run.run_id,
                step_id=step.step_id,
                description=step.config.get("description", step.name),
                context={"step": step.to_dict(), "run_id": run.run_id},
            )
            self.store.save_approval(approval)
            return {"approval_id": approval.approval_id}

        if step.step_type == StepType.CONDITION:
            context = {**run.input_data, **run.output_data}
            outcome = self._eval_condition(step.config.get("expression", ""), context)
            branch = (step.config.get("true_next") if outcome
                      else step.config.get("false_next"))
            return {"condition_result": outcome, "_next_step_id": branch}

        if step.step_type == StepType.TRANSFORM:
            changed = []
            out: Dict[str, Any] = {}
            for key, value in (step.config.get("set") or {}).items():
                out[key] = value; changed.append(key)
            for key in step.config.get("upper") or []:
                if isinstance(run.output_data.get(key), str):
                    out[key] = run.output_data[key].upper(); changed.append(key)
            for key in step.config.get("lower") or []:
                if isinstance(run.output_data.get(key), str):
                    out[key] = run.output_data[key].lower(); changed.append(key)
            for old, new in (step.config.get("rename") or {}).items():
                if old in run.output_data:
                    out[new] = run.output_data[old]; changed.append(new)
            out["transformed_keys"] = changed
            return out

        if step.step_type == StepType.SUBAGENT:
            sub_agent = step.config.get("agent_id")
            sub_workflow = step.config.get("workflow_id")
            if not sub_agent or not sub_workflow:
                raise ValueError("Subagent step requires agent_id and workflow_id in config")
            sub_run = self.start_run(sub_agent, sub_workflow,
                                     input_data=dict(run.output_data))
            if sub_run.status == AgentStatus.FAILED:
                raise RuntimeError(f"Subagent run failed: {sub_run.error}")
            return {"subagent_run_id": sub_run.run_id,
                    "subagent_output": sub_run.output_data}

        raise ValueError(f"Unknown step type: {step.step_type}")

    # Approval gates --------------------------------------------------------

    def approve(self, approval_id: str, decided_by: str = "human") -> ApprovalRequest:
        ap = self.store.get_approval(approval_id)
        if not ap:
            raise ValueError(f"Approval not found: {approval_id}")
        if ap.decision != ApprovalDecision.PENDING:
            raise ValueError(f"Approval already decided: {ap.decision}")
        ap.decision = ApprovalDecision.APPROVED
        ap.decided_at = int(time.time())
        ap.decided_by = decided_by
        self.store.save_approval(ap)
        # Resume the paused run at the step after the approval gate.
        run = self.store.get_run(ap.run_id)
        if run and run.status == AgentStatus.WAITING_APPROVAL:
            agent = self.store.get_agent(run.agent_id)
            workflow = self.store.get_workflow(run.workflow_id)
            if agent and workflow:
                ids = [s.step_id for s in workflow.steps]
                start = ids.index(ap.step_id) + 1 if ap.step_id in ids else len(ids)
                self._execute_run(run, agent, workflow, start_index=start)
        return ap

    def reject(self, approval_id: str, reason: str = "", decided_by: str = "human") -> ApprovalRequest:
        ap = self.store.get_approval(approval_id)
        if not ap:
            raise ValueError(f"Approval not found: {approval_id}")
        if ap.decision != ApprovalDecision.PENDING:
            raise ValueError(f"Approval already decided: {ap.decision}")
        ap.decision = ApprovalDecision.REJECTED
        ap.decided_at = int(time.time())
        ap.decided_by = decided_by
        ap.rejection_reason = reason
        self.store.save_approval(ap)

        # Mark associated run as failed
        run = self.store.get_run(ap.run_id)
        if run:
            run.status = AgentStatus.FAILED
            run.error = f"Rejected at step {ap.step_id}: {reason}"
            self.store.save_run(run)
        return ap

    def pending_approvals(self) -> List[ApprovalRequest]:
        return self.store.pending_approvals()

    # Checkpoint / resume ---------------------------------------------------

    def get_checkpoints(self, run_id: str) -> List[Checkpoint]:
        return self.store.checkpoints_for_run(run_id)

    def resume_from_checkpoint(self, run_id: str, checkpoint_id: str) -> AgentRun:
        """Restore state from a checkpoint of THIS run and execute the
        remaining steps from that checkpoint's step."""
        run = self.store.get_run(run_id)
        if not run:
            raise ValueError(f"Run not found: {run_id}")
        cp = self.store.get_checkpoint(checkpoint_id)
        if not cp:
            raise ValueError(f"Checkpoint not found: {checkpoint_id}")
        if cp.run_id != run_id:
            raise ValueError("Checkpoint does not belong to this run")
        agent = self.store.get_agent(run.agent_id)
        workflow = self.store.get_workflow(run.workflow_id)
        if not agent or not workflow:
            raise ValueError("Agent or workflow no longer available for resume")
        run.steps_completed = list(cp.state.get("steps_done", []))
        run.output_data = dict(cp.state.get("output", {}))
        run.error = None
        ids = [s.step_id for s in workflow.steps]
        start = ids.index(cp.current_step_id) if cp.current_step_id in ids else 0
        self._execute_run(run, agent, workflow, start_index=start)
        return self.store.get_run(run.run_id)

    # Analytics -------------------------------------------------------------

    def run_summary(self, agent_id: str) -> Dict[str, Any]:
        runs = self.store.runs_for_agent(agent_id)
        status_counts: Dict[str, int] = {}
        for r in runs:
            status_counts[r.status] = status_counts.get(r.status, 0) + 1
        return {
            "total_runs": len(runs),
            "by_status": status_counts,
        }


# ---------------------------------------------------------------------------
# Multi-Agent Orchestrator
# ---------------------------------------------------------------------------

class MultiAgentOrchestrator:
    """
    Orchestrates multiple agents working as a pipeline or DAG.
    Each agent receives the output of the previous as input.
    """

    def __init__(self, executor: AgentExecutor) -> None:
        self.executor = executor

    def run_pipeline(
        self,
        pipeline: List[Tuple[str, str]],   # [(agent_id, workflow_id), ...]
        initial_input: Optional[Dict[str, Any]] = None,
    ) -> List[AgentRun]:
        """
        Run agents sequentially, passing output forward.
        Returns all runs in order.
        """
        runs: List[AgentRun] = []
        current_input = initial_input or {}

        for agent_id, workflow_id in pipeline:
            run = self.executor.start_run(agent_id, workflow_id, input_data=current_input)
            runs.append(run)
            if run.status == AgentStatus.FAILED:
                break  # Pipeline stops on failure
            # Pass output of this run as input to next
            current_input = dict(run.output_data)

        return runs


# Copyright © 2026 Devin B. Royal. All Rights Reserved.
