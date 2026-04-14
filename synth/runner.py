from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from rich.console import Console


console = Console()


def _ensure_parent(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_synth(config: dict[str, Any]) -> dict[str, Any]:
    """Minimal, config-driven synthetic pipeline.

    This implementation focuses on making the configured pipeline runnable:
    - Reads seed instructions JSONL if present
    - Generates a simple evolved set via deterministic operators (no API calls)
    - Writes configured output files under `data/`
    """

    evol_cfg = config.get("evol_instruct", {}) or {}
    seed_file = evol_cfg.get("seed_file", "data/seed_instructions.jsonl")
    out_file = evol_cfg.get("output_file", "data/evolved_instructions.jsonl")
    rounds = int(evol_cfg.get("evolution_rounds", 1))
    operators = evol_cfg.get("operators", []) or []

    if not os.path.exists(seed_file):
        console.print(f"[yellow]Seed file not found[/yellow]: {seed_file} (skipping evol_instruct)")
        evolved: list[dict[str, Any]] = []
    else:
        seeds = _read_jsonl(seed_file)
        evolved = []
        for s in seeds:
            prompt = s.get("instruction") or s.get("prompt") or s.get("text") or ""
            if not prompt:
                continue
            cur = prompt
            for _ in range(rounds):
                for op in operators:
                    cur = _apply_operator(cur, op)
            evolved.append({"id": s.get("id"), "instruction": cur, "source": "evol_instruct"})

        _write_jsonl(out_file, evolved)
        console.print(f"[bold]Wrote[/bold] evolved instructions to {out_file} ({len(evolved)})")

    # Persona generation (minimal stub: copy evolved instructions with persona label)
    persona_cfg = config.get("persona_generator", {}) or {}
    personas = persona_cfg.get("personas", []) or []
    persona_out = persona_cfg.get("output_file", "data/persona_responses.jsonl")
    persona_rows: list[dict[str, Any]] = []
    for e in evolved:
        for p in personas:
            persona_rows.append(
                {
                    "id": f"{e.get('id','')}_{p}",
                    "persona": p,
                    "instruction": e["instruction"],
                    "response": "",
                    "note": "response generation not implemented in minimal runner",
                }
            )
    if persona_rows:
        _write_jsonl(persona_out, persona_rows)
        console.print(f"[bold]Wrote[/bold] persona response skeletons to {persona_out} ({len(persona_rows)})")

    return {"status": "ok", "evolved_count": len(evolved)}


def _apply_operator(text: str, op: str) -> str:
    op = (op or "").strip().lower()
    if op == "add_constraints":
        return text + " (Add 2 explicit constraints and follow them.)"
    if op == "deepen":
        return text + " Explain at a deeper technical level and include assumptions."
    if op == "concretize":
        return text + " Make the task concrete by using a specific real-world scenario."
    if op == "increase_reasoning":
        return text + " Show step-by-step reasoning before the final answer."
    if op == "breadth":
        return text + " Provide an additional, related example in a different domain."
    return text

