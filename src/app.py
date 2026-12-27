# Copyright © 2026 Devin B. Royal. All Rights Reserved.
"""
JAVA1KIND™ AI Agent Engineering Toolkit
Product ID: J1K-AET-011
Flask Web Application — Complete Rewrite

Fully wired to AgentExecutor / AgentStore / ToolRegistry so that
POST /workflows/<id>/execute ACTUALLY runs the workflow instead of
only creating a DB record.
"""

import json
import os
import secrets
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from flask import (
    Flask, Blueprint, render_template, request,
    redirect, url_for, flash, jsonify,
)
from flask_login import (
    LoginManager, UserMixin, login_required,
    login_user, logout_user, current_user,
)
from flask_sqlalchemy import SQLAlchemy
from flask_wtf.csrf import CSRFProtect
from werkzeug.security import generate_password_hash, check_password_hash

from core.agent_toolkit import (
    AgentStore,
    ToolRegistry,
    WorkflowDesigner,
    AgentExecutor,
    MultiAgentOrchestrator,
    MockLLMProvider,
    AgentConfig,
    Workflow,
    WorkflowStep,
    StepType,
)

# ---------------------------------------------------------------------------
# Module-level engine objects
# ---------------------------------------------------------------------------

_store    = AgentStore()
_registry = ToolRegistry()
_llm      = MockLLMProvider()
_executor = AgentExecutor(_store, _registry, _llm)
_orchestrator = MultiAgentOrchestrator(_executor)

# Default tool registrations
_registry.register(
    "echo",
    lambda text="": f"Echo: {text}",
    {"type": "object", "properties": {"text": {"type": "string"}}},
)
_registry.register(
    "get_time",
    lambda: str(time.time()),
    {},
)
_registry.register(
    "count_words",
    lambda text="": len(text.split()),
    {"type": "object", "properties": {"text": {"type": "string"}}},
)
_registry.register(
    "to_upper",
    lambda text="": text.upper(),
    {"type": "object", "properties": {"text": {"type": "string"}}},
)

# ---------------------------------------------------------------------------
# Flask app & extensions
# ---------------------------------------------------------------------------

DATA_DIR = os.environ.get("DATA_DIR", str(Path.home() / ".java1kind" / "aet"))
Path(DATA_DIR).mkdir(parents=True, exist_ok=True)

app = Flask(__name__, template_folder="templates")
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", secrets.token_hex(32))
app.config["SQLALCHEMY_DATABASE_URI"] = os.environ.get(
    "DATABASE_URL", f"sqlite:///{DATA_DIR}/app.db"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["WTF_CSRF_TIME_LIMIT"] = None
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

db          = SQLAlchemy(app)
csrf        = CSRFProtect(app)
login_mgr   = LoginManager(app)
login_mgr.login_view = "auth.login"

# ---------------------------------------------------------------------------
# SQLAlchemy models
# ---------------------------------------------------------------------------

class User(UserMixin, db.Model):
    __tablename__ = "users"
    id            = db.Column(db.Integer, primary_key=True)
    name          = db.Column(db.String(200), nullable=False)
    email         = db.Column(db.String(200), unique=True, nullable=False)
    password_hash = db.Column(db.String(500), nullable=False)
    is_admin      = db.Column(db.Boolean, default=True)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)

    def set_password(self, pw: str) -> None:
        self.password_hash = generate_password_hash(pw)

    def check_password(self, pw: str) -> bool:
        return check_password_hash(self.password_hash, pw)


class AgentModel(db.Model):
    """SQLAlchemy row that also owns a live AgentConfig in _store."""
    __tablename__ = "agents"
    id            = db.Column(db.Integer, primary_key=True)
    engine_id     = db.Column(db.String(50), unique=True, nullable=False)   # AgentConfig.agent_id
    name          = db.Column(db.String(200), nullable=False)
    agent_type    = db.Column(db.String(100), default="chat")
    model         = db.Column(db.String(100), default="mock-model")
    system_prompt = db.Column(db.Text, default="You are a helpful assistant.")
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)
    executions    = db.relationship("ExecutionModel", backref="agent", lazy="dynamic")


class WorkflowModel(db.Model):
    """SQLAlchemy row + live Workflow in _store."""
    __tablename__ = "workflows"
    id            = db.Column(db.Integer, primary_key=True)
    engine_id     = db.Column(db.String(50), unique=True, nullable=False)   # Workflow.workflow_id
    name          = db.Column(db.String(200), nullable=False)
    description   = db.Column(db.Text, default="")
    steps_json    = db.Column(db.Text, default="[]")           # serialised step list
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)
    executions    = db.relationship("ExecutionModel", backref="workflow", lazy="dynamic")

    @property
    def step_count(self) -> int:
        try:
            return len(json.loads(self.steps_json))
        except Exception:
            return 0


class ExecutionModel(db.Model):
    """One AgentRun tracked in the DB."""
    __tablename__ = "executions"
    id            = db.Column(db.Integer, primary_key=True)
    run_id        = db.Column(db.String(50), unique=True, nullable=False)   # AgentRun.run_id
    agent_id      = db.Column(db.Integer, db.ForeignKey("agents.id"), nullable=True)
    workflow_id   = db.Column(db.Integer, db.ForeignKey("workflows.id"), nullable=True)
    status        = db.Column(db.String(50), default="running")
    result_json   = db.Column(db.Text, default="{}")
    tokens_used   = db.Column(db.Integer, default=0)
    error         = db.Column(db.Text, default="")
    started_at    = db.Column(db.DateTime, default=datetime.utcnow)
    finished_at   = db.Column(db.DateTime, nullable=True)
    checkpoints   = db.relationship("CheckpointModel", backref="execution", lazy="dynamic")

    @property
    def duration_s(self) -> str:
        if self.finished_at and self.started_at:
            d = (self.finished_at - self.started_at).total_seconds()
            return f"{d:.1f}s"
        return "—"


class CheckpointModel(db.Model):
    __tablename__  = "checkpoints"
    id             = db.Column(db.Integer, primary_key=True)
    execution_id   = db.Column(db.Integer, db.ForeignKey("executions.id"), nullable=False)
    checkpoint_id  = db.Column(db.String(50), nullable=False)
    step_id        = db.Column(db.String(50), default="")
    state_json     = db.Column(db.Text, default="{}")
    created_at     = db.Column(db.DateTime, default=datetime.utcnow)


# ---------------------------------------------------------------------------
# User loader
# ---------------------------------------------------------------------------

@login_mgr.user_loader
def load_user(user_id: str):
    return User.query.get(int(user_id))

# ---------------------------------------------------------------------------
# Auth blueprint
# ---------------------------------------------------------------------------

def _safe_next(target):
    """Only allow local redirect targets (blocks open-redirect via ?next=)."""
    if target and target.startswith("/") and not target.startswith("//"):
        return target
    return url_for("main.dashboard")


auth = Blueprint("auth", __name__)


@auth.route("/setup", methods=["GET", "POST"])
def setup():
    if User.query.first():
        return redirect(url_for("auth.login"))
    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""
        if not name or "@" not in email or len(password) < 8:
            flash("Name, a valid email, and a password of at least 8 characters are required.", "error")
            return render_template("setup.html"), 400
        u = User(name=name, email=email)
        u.set_password(password)
        db.session.add(u)
        db.session.commit()
        login_user(u)
        flash("Account created. Welcome to AI Agent Engineering Toolkit!", "success")
        return redirect(url_for("main.dashboard"))
    return render_template("setup.html")


@auth.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    if not User.query.first():
        return redirect(url_for("auth.setup"))
    if request.method == "POST":
        u = User.query.filter_by(email=request.form["email"]).first()
        if u and u.check_password(request.form["password"]):
            login_user(u)
            return redirect(_safe_next(request.args.get("next")))
        flash("Invalid email or password.", "error")
    return render_template("login.html")


@auth.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("auth.login"))

# ---------------------------------------------------------------------------
# Main blueprint
# ---------------------------------------------------------------------------

main = Blueprint("main", __name__)


# ── Dashboard ───────────────────────────────────────────────────────────────

@main.route("/")
@login_required
def dashboard():
    agent_count    = AgentModel.query.count()
    workflow_count = WorkflowModel.query.count()
    exec_count     = ExecutionModel.query.count()
    pending_count  = len(_store.pending_approvals())

    recent = ExecutionModel.query.order_by(
        ExecutionModel.started_at.desc()
    ).limit(5).all()

    completed = ExecutionModel.query.filter_by(status="completed").count()
    failed    = ExecutionModel.query.filter_by(status="failed").count()
    running   = ExecutionModel.query.filter_by(status="running").count()

    return render_template(
        "dashboard.html",
        agent_count=agent_count,
        workflow_count=workflow_count,
        exec_count=exec_count,
        pending_count=pending_count,
        recent=recent,
        completed=completed,
        failed=failed,
        running=running,
    )


# ── Agents ───────────────────────────────────────────────────────────────────

@main.route("/agents", methods=["GET", "POST"])
@login_required
def agents():
    if request.method == "POST":
        name          = request.form.get("name", "").strip()
        agent_type    = request.form.get("agent_type", "chat").strip()
        model         = request.form.get("model", "mock-model").strip()
        system_prompt = request.form.get("system_prompt", "You are a helpful assistant.")

        if not name:
            flash("Agent name is required.", "error")
            return redirect(url_for("main.agents"))

        # Register in live engine
        agent_cfg = _executor.register_agent(
            name=name,
            description=f"{agent_type} agent",
            provider="mock",
            model=model,
            system_prompt=system_prompt,
        )

        # Persist to DB
        row = AgentModel(
            engine_id=agent_cfg.agent_id,
            name=name,
            agent_type=agent_type,
            model=model,
            system_prompt=system_prompt,
        )
        db.session.add(row)
        db.session.commit()
        flash(f"Agent '{name}' created.", "success")
        return redirect(url_for("main.agents"))

    items = AgentModel.query.order_by(AgentModel.created_at.desc()).all()
    return render_template("agents.html", agents=items)


@main.route("/agents/<int:agent_id>")
@login_required
def agent_detail(agent_id: int):
    row  = AgentModel.query.get_or_404(agent_id)
    runs = ExecutionModel.query.filter_by(agent_id=row.id).order_by(
        ExecutionModel.started_at.desc()
    ).all()
    cfg  = _store.get_agent(row.engine_id)
    return render_template("agent_detail.html", agent=row, executions=runs, cfg=cfg)


# ── Workflows ────────────────────────────────────────────────────────────────

@main.route("/workflows", methods=["GET", "POST"])
@login_required
def workflows():
    if request.method == "POST":
        name        = request.form.get("name", "").strip()
        description = request.form.get("description", "").strip()

        if not name:
            flash("Workflow name is required.", "error")
            return redirect(url_for("main.workflows"))

        # Build a default 3-step workflow via WorkflowDesigner
        designer = (
            WorkflowDesigner(name, description)
            .add_llm_prompt("Plan", "Describe the task and create a plan.")
            .add_tool_call("Echo result", "echo", {"text": "Workflow executed."})
            .add_transform("Finalise")
        )
        wf = designer.build()
        _store.save_workflow(wf)

        row = WorkflowModel(
            engine_id=wf.workflow_id,
            name=name,
            description=description,
            steps_json=json.dumps([s.to_dict() for s in wf.steps]),
        )
        db.session.add(row)
        db.session.commit()
        flash(f"Workflow '{name}' created with {len(wf.steps)} steps.", "success")
        return redirect(url_for("main.workflows"))

    items = WorkflowModel.query.order_by(WorkflowModel.created_at.desc()).all()
    return render_template("workflows.html", workflows=items)


@main.route("/workflows/<int:workflow_id>")
@login_required
def workflow_detail(workflow_id: int):
    row   = WorkflowModel.query.get_or_404(workflow_id)
    runs  = ExecutionModel.query.filter_by(workflow_id=row.id).order_by(
        ExecutionModel.started_at.desc()
    ).all()
    agents_list = AgentModel.query.order_by(AgentModel.name).all()
    try:
        steps = json.loads(row.steps_json)
    except Exception:
        steps = []
    return render_template(
        "workflow_detail.html",
        workflow=row,
        executions=runs,
        agents=agents_list,
        steps=steps,
    )


@main.route("/workflows/<int:workflow_id>/execute", methods=["POST"])
@login_required
def execute_workflow(workflow_id: int):
    """
    ACTUALLY calls AgentExecutor.start_run().
    Returns JSON: {ok, run_id, status, steps_completed, tokens_used, error}.
    """
    wf_row = WorkflowModel.query.get_or_404(workflow_id)

    # Determine which agent to use
    if request.is_json:
        agent_id_str = str((request.get_json(silent=True) or {}).get("agent_id", ""))
    else:
        agent_id_str = request.form.get("agent_id", "") or ""

    agent_row = None
    if agent_id_str:
        try:
            agent_row = AgentModel.query.get(int(agent_id_str))
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "Invalid agent_id."}), 400

    # If no agent specified, use the first available; create a default if none exist
    if not agent_row:
        agent_row = AgentModel.query.first()

    if not agent_row:
        # Auto-create a default agent
        cfg = _executor.register_agent(
            name="Default Agent",
            description="Auto-created default agent",
            provider="mock",
            model="mock-model",
        )
        agent_row = AgentModel(
            engine_id=cfg.agent_id,
            name="Default Agent",
            agent_type="chat",
            model="mock-model",
        )
        db.session.add(agent_row)
        db.session.commit()

    # Ensure the engine has the agent config
    if not _store.get_agent(agent_row.engine_id):
        _executor.register_agent(
            name=agent_row.name,
            description=f"{agent_row.agent_type} agent",
            provider="mock",
            model=agent_row.model,
            system_prompt=agent_row.system_prompt,
        )
        # The register_agent call creates a new ID — patch engine_id to match
        # Find by name and re-link
        for ac in _store.list_agents():
            if ac.name == agent_row.name:
                agent_row.engine_id = ac.agent_id
                db.session.commit()
                break

    # Ensure workflow lives in the engine store
    if not _store.get_workflow(wf_row.engine_id):
        try:
            steps_data = json.loads(wf_row.steps_json)
        except Exception:
            steps_data = []

        wf_obj = Workflow(
            workflow_id=wf_row.engine_id,
            name=wf_row.name,
            description=wf_row.description,
            steps=[
                WorkflowStep(
                    step_id=s.get("step_id", f"step_{i}"),
                    step_type=s.get("step_type", StepType.TRANSFORM),
                    name=s.get("name", f"Step {i}"),
                    config=s.get("config", {}),
                    next_step_id=s.get("next_step_id"),
                    on_failure=s.get("on_failure"),
                )
                for i, s in enumerate(steps_data)
            ],
        )
        # If no steps were serialised, give a minimal default
        if not wf_obj.steps:
            wf_obj.steps = [
                WorkflowStep(
                    step_id="step_1",
                    step_type=StepType.LLM_PROMPT,
                    name="Run",
                    config={"prompt": "Execute workflow."},
                )
            ]
        _store.save_workflow(wf_obj)

    # Create a placeholder DB row (status=running)
    exec_row = ExecutionModel(
        run_id=f"pending_{secrets.token_hex(6)}",   # will be replaced after start_run
        agent_id=agent_row.id,
        workflow_id=wf_row.id,
        status="running",
    )
    db.session.add(exec_row)
    db.session.commit()

    # ── ACTUALLY EXECUTE ──────────────────────────────────────────────────
    try:
        agent_run = _executor.start_run(
            agent_id=agent_row.engine_id,
            workflow_id=wf_row.engine_id,
            input_data={"source": "web_ui", "workflow_name": wf_row.name},
        )
    except Exception as exc:
        exec_row.status    = "failed"
        exec_row.error     = str(exc)
        exec_row.finished_at = datetime.utcnow()
        db.session.commit()
        return jsonify({"ok": False, "error": str(exc)}), 500

    # Persist real run data
    exec_row.run_id      = agent_run.run_id
    exec_row.status      = agent_run.status
    exec_row.error       = agent_run.error or ""
    exec_row.finished_at = (
        datetime.utcfromtimestamp(agent_run.completed_at)
        if agent_run.completed_at else datetime.utcnow()
    )
    # The mock provider reports no token usage; 0 means "not reported",
    # never a fabricated count.
    output_str         = json.dumps(agent_run.output_data)
    exec_row.tokens_used = 0
    exec_row.result_json = output_str
    db.session.commit()

    # Persist checkpoints to DB
    for cp_id in agent_run.checkpoints:
        cp = _store.get_checkpoint(cp_id)
        if cp:
            cp_row = CheckpointModel(
                execution_id=exec_row.id,
                checkpoint_id=cp.checkpoint_id,
                step_id=cp.current_step_id,
                state_json=json.dumps(cp.state),
            )
            db.session.add(cp_row)
    db.session.commit()

    return jsonify({
        "ok":             True,
        "run_id":         agent_run.run_id,
        "status":         agent_run.status,
        "steps_completed": agent_run.steps_completed,
        "tokens_used":    exec_row.tokens_used,
        "output":         agent_run.output_data,
        "error":          agent_run.error,
    })


# ── Executions ───────────────────────────────────────────────────────────────

@main.route("/executions")
@login_required
def executions():
    items = ExecutionModel.query.order_by(
        ExecutionModel.started_at.desc()
    ).all()
    return render_template("executions.html", executions=items)


@main.route("/executions/<int:exec_id>")
@login_required
def execution_detail(exec_id: int):
    row   = ExecutionModel.query.get_or_404(exec_id)
    cps   = CheckpointModel.query.filter_by(execution_id=row.id).all()
    # Pull live approval requests for this run
    approvals = _store.approvals_for_run(row.run_id)
    try:
        output = json.loads(row.result_json)
    except Exception:
        output = {}
    return render_template(
        "execution_detail.html",
        execution=row,
        checkpoints=cps,
        approvals=approvals,
        output=output,
    )


@main.route("/executions/<int:exec_id>/approve", methods=["POST"])
@login_required
def approve_execution(exec_id: int):
    row         = ExecutionModel.query.get_or_404(exec_id)
    approval_id = request.form.get("approval_id", "")
    if not approval_id:
        flash("No approval ID supplied.", "error")
        return redirect(url_for("main.execution_detail", exec_id=exec_id))
    if approval_id not in {a.approval_id for a in _store.approvals_for_run(row.run_id)}:
        flash("Approval does not belong to this execution.", "error")
        return redirect(url_for("main.execution_detail", exec_id=exec_id))
    try:
        _executor.approve(approval_id, decided_by=current_user.email)
        run = _store.get_run(row.run_id)
        if run:
            row.status = run.status
            row.error = run.error or ""
            row.result_json = json.dumps(run.output_data)
            if run.completed_at:
                row.finished_at = datetime.utcfromtimestamp(run.completed_at)
            known = {c.checkpoint_id for c in row.checkpoints.all()}
            for cp_id in run.checkpoints:
                if cp_id not in known:
                    cp = _store.get_checkpoint(cp_id)
                    if cp:
                        db.session.add(CheckpointModel(
                            execution_id=row.id, checkpoint_id=cp.checkpoint_id,
                            step_id=cp.current_step_id,
                            state_json=json.dumps(cp.state)))
            db.session.commit()
        flash("Approval granted; execution resumed.", "success")
    except Exception as exc:
        flash(f"Approval failed: {exc}", "error")
    return redirect(url_for("main.execution_detail", exec_id=exec_id))


# ── Tools page ───────────────────────────────────────────────────────────────

@main.route("/tools")
@login_required
def tools():
    tool_list = _registry.list_tools()
    return render_template("tools.html", tools=tool_list)


# ── API endpoints ────────────────────────────────────────────────────────────

@main.route("/api/tools")
@login_required
def api_tools():
    return jsonify({"ok": True, "tools": _registry.list_tools()})


@main.route("/api/stats")
@login_required
def api_stats():
    return jsonify({
        "ok":             True,
        "agents":         AgentModel.query.count(),
        "workflows":      WorkflowModel.query.count(),
        "executions":     ExecutionModel.query.count(),
        "pending_approvals": len(_store.pending_approvals()),
        "completed":      ExecutionModel.query.filter_by(status="completed").count(),
        "failed":         ExecutionModel.query.filter_by(status="failed").count(),
        "tools":          len(_registry.list_tools()),
    })


# ---------------------------------------------------------------------------
# App init
# ---------------------------------------------------------------------------

app.register_blueprint(auth)
app.register_blueprint(main)


@app.before_request
def first_run_check():
    allowed = ["auth.setup", "auth.login", "static"]
    if request.endpoint and not any(request.endpoint.startswith(e) for e in allowed):
        if not User.query.first():
            return redirect(url_for("auth.setup"))


with app.app_context():
    db.create_all()

if __name__ == "__main__":
    port  = int(os.environ.get("PORT", os.environ.get("FLASK_PORT", 5011)))
    host  = os.environ.get("HOST", "127.0.0.1")
    debug = os.environ.get("DEBUG", "").lower() == "true"
    print("JAVA1KIND™ AI Agent Engineering Toolkit — J1K-AET-011")
    print("Copyright © 2026 Devin B. Royal. All Rights Reserved.")
    print(f"Running at http://{host}:{port}")
    app.run(host=host, port=port, debug=debug)

# Copyright © 2026 Devin B. Royal. All Rights Reserved.
