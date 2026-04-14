"""
RedSynth CLI entrypoint.

This module exists to satisfy setup.py's console script:
  redsynth=redsynth:main
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import click
import yaml
from rich.console import Console

from redteam.runner import run_redteam
from synth.runner import run_synth


console = Console()


def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise click.ClickException("Config must be a YAML mapping at the top level.")
    return data


def _ensure_parent(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


@click.group()
def cli() -> None:
    """RedSynth: red teaming + synthetic data engine."""


@cli.command("redteam")
@click.option("--config", "config_path", required=True, type=click.Path(exists=True, dir_okay=False))
def redteam_cmd(config_path: str) -> None:
    """Run red teaming as configured by YAML."""
    cfg = _load_yaml(config_path)
    results = run_redteam(cfg)
    out_dir = cfg.get("evaluation", {}).get("output_dir", "data/redteam_results")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out_file = os.path.join(out_dir, "results.json")
    _ensure_parent(out_file)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    console.print(f"[bold]Saved[/bold] redteam results to {out_file}")


@cli.command("synth")
@click.option("--config", "config_path", required=True, type=click.Path(exists=True, dir_okay=False))
def synth_cmd(config_path: str) -> None:
    """Run synthetic data pipeline as configured by YAML."""
    cfg = _load_yaml(config_path)
    results = run_synth(cfg)
    console.print(f"[bold]Completed[/bold] synth run: {results.get('status','ok')}")


def main() -> None:
    cli()

