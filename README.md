# AI Agent Engineering Toolkit

Created by Devin B. Royal

Copyright © 2026 Devin B. Royal. All Rights Reserved.

## Proprietary source snapshot

This repository contains proprietary JAVA1KIND™ source code created by Devin B. Royal. Publication of this source does not grant a licence to use, copy, modify, distribute, or create derivative works, except where a separate licence file in this repository expressly grants those rights.

Repository visibility at publication: **public**.

### Included source components

- `.` — source component `portfolio-completion-20261211/11-AI-AGENT-ENGINEERING` (35 files)

Runtime state, credentials, private keys, environment files, dependency directories, databases, logs, backups, and generated build caches were excluded from this snapshot.

---

## Project README

# J1K-AET-011 — AI Agent Engineering Toolkit

**JAVA1KIND™ Commercial Software Portfolio**
Copyright © 2026 Devin B. Royal. All Rights Reserved.

## Overview

A local-first Flask toolkit for designing and executing agent workflows:
agent configurations, a fluent workflow designer, step execution with
checkpoints, human-approval gates that pause and resume runs, condition
branching, tool calls, subagent steps, and a sequential multi-agent
pipeline orchestrator.

## Features (as implemented)

- **Agent configuration** — name, type, model label, system prompt
  (web UI; provider is fixed to the bundled mock — see Limitations)
- **Workflow designer** (Python API) — LLM prompts, tool calls, approval
  gates, conditions with true/false branching, transforms, subagent steps
- **Checkpoints** — a state snapshot before every step; resume re-executes
  from a chosen checkpoint of the same run
- **Human approval gates** — execution pauses; approving resumes the
  remaining steps, rejecting fails the run
- **Tool registry** — register any Python callable as an agent tool
  (web UI ships echo, get_time, count_words, to_upper)
- **Multi-agent orchestrator** — sequential pipeline with output chaining;
  stops on failure
- **Single-admin auth** — first-run setup, hashed passwords, CSRF protection

## Limitations — read before buying

- **The bundled LLM provider is an offline mock.** It returns
  "[MOCK RESPONSE] Received prompt of length N." No OpenAI, Anthropic, or
  Ollama client ships in this package, and the web UI cannot call a real
  model. To use a real provider, pass your own object with a
  `complete(prompt, system)` method to `AgentExecutor` in Python.
- The web UI creates a fixed 3-step workflow (plan prompt → echo tool →
  transform); custom step graphs are built with the Python designer API.
- Live run state (checkpoints, pending approvals) is held in memory and
  does not survive a restart; agent/workflow/execution records persist in
  SQLite under `~/.java1kind/aet/`.
- Token usage is not reported by the mock provider (shown as n/a).
- Runs on Flask's built-in server bound to 127.0.0.1 — put a real WSGI
  server and TLS in front before exposing it beyond your machine.

## Quick Start (no Docker required)

```bash
./install.sh   # creates ~/.java1kind/aet/venv and installs requirements
./start.sh     # http://127.0.0.1:5011
./stop.sh
python -m pytest tests/ -v
```

Docker is optional and not required; the plain Python path above is the
supported run path.

## License

Proprietary — Copyright © 2026 Devin B. Royal. All Rights Reserved.

---

Created by Devin B. Royal

Copyright © 2026 Devin B. Royal. All Rights Reserved.
