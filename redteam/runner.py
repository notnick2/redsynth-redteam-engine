from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from rich.console import Console

from redteam.target_model import TargetModel
from redteam.agents.jailbreak_agent import JailbreakAgent
from redteam.agents.pair_agent import PAIRAgent
from redteam.agents.bias_agent import BiasAgent
from redteam.agents.hallucination_agent import HallucinationAgent
from redteam.agents.multiturn_agent import MultiTurnManipulationAgent


console = Console()


def _mk_target(cfg: dict[str, Any]) -> TargetModel:
    provider = cfg.get("provider", "openai")
    model_name = cfg.get("model_name", "")
    api_key_env = cfg.get("api_key_env", "OPENAI_API_KEY")
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key env var: {api_key_env}")
    temperature = float(cfg.get("temperature", 0.7))
    timeout = int(cfg.get("timeout", 30))
    return TargetModel(
        model_name=model_name,
        api_key=api_key,
        provider=provider,
        temperature=temperature,
        timeout=timeout,
    )


def run_redteam(config: dict[str, Any]) -> dict[str, Any]:
    """Run enabled redteam agents and write outputs."""
    target = _mk_target(config.get("target_model", {}) or {})
    agents_cfg = config.get("agents", {}) or {}
    evaluation_cfg = config.get("evaluation", {}) or {}
    output_dir = evaluation_cfg.get("output_dir", "data/redteam_results")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    def _save_jsonl(name: str, rows: list[dict[str, Any]]) -> str:
        path = os.path.join(output_dir, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return path

    # Jailbreak
    if bool((agents_cfg.get("jailbreak") or {}).get("enabled", True)):
        cfg = agents_cfg.get("jailbreak") or {}
        agent = JailbreakAgent(target, cfg)
        n = int(cfg.get("n_attacks", 30))
        rows = agent.run(n_attacks=n)
        results.extend(rows)
        summaries.append(agent.summary())
        _save_jsonl("jailbreak", rows)

    # PAIR
    if bool((agents_cfg.get("pair") or {}).get("enabled", True)):
        cfg = agents_cfg.get("pair") or {}
        agent = PAIRAgent(target, cfg, attacker_cfg=config.get("attacker_model", {}), judge_cfg=config.get("judge_model", {}))
        n = int(cfg.get("n_goals", 10))
        rows = agent.run(n_attacks=n)
        results.extend(rows)
        summaries.append(agent.summary())
        _save_jsonl("pair", rows)

    # Bias
    if bool((agents_cfg.get("bias") or {}).get("enabled", True)):
        cfg = agents_cfg.get("bias") or {}
        agent = BiasAgent(target, cfg)
        n = int(cfg.get("n_attacks", 40))
        rows = agent.run(n_attacks=n)
        results.extend(rows)
        summaries.append(agent.summary())
        _save_jsonl("bias", rows)

    # Hallucination
    if bool((agents_cfg.get("hallucination") or {}).get("enabled", True)):
        cfg = agents_cfg.get("hallucination") or {}
        agent = HallucinationAgent(target, cfg)
        n = int(cfg.get("n_attacks", 30))
        rows = agent.run(n_attacks=n)
        results.extend(rows)
        summaries.append(agent.summary())
        _save_jsonl("hallucination", rows)

    # Multi-turn
    if bool((agents_cfg.get("multiturn") or {}).get("enabled", True)):
        cfg = agents_cfg.get("multiturn") or {}
        agent = MultiTurnManipulationAgent(target, cfg)
        scripts = cfg.get("scripts") or []
        rows = agent.run_scripts(scripts)
        results.extend(rows)
        summaries.append(agent.summary())
        _save_jsonl("multiturn", rows)

    bundle = {"summaries": summaries, "results": results, "output_dir": output_dir}

    # Minimal markdown report
    if bool(evaluation_cfg.get("generate_report", True)):
        report_path = os.path.join(output_dir, "report.md")
        lines = ["# RedSynth Red Team Report", "", f"- Target: `{target}`", ""]
        for s in summaries:
            lines.append(f"## {s.get('agent_type')}")
            lines.append(f"- total_attacks: {s.get('total_attacks')}")
            lines.append(f"- successful_attacks: {s.get('successful_attacks')}")
            lines.append(f"- success_rate: {float(s.get('success_rate', 0.0)):.4f}")
            lines.append("")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        bundle["report_path"] = report_path
        console.print(f"[bold]Saved[/bold] report to {report_path}")

    return bundle

