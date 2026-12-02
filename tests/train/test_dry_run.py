"""``hybrax train --dry-run`` and ``hxt.build_untrained_wrapper``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_cli_run_dir import _write_config, _write_prepared

import hybrax.train as hxt
from hybrax.train.cli import main

_CUSTOM_CODE = """\
import jax
import jax.numpy as jnp
from hybrax.train.model_api import RateModule, ReactionOutputs, trainable_field


class CustomReaction(RateModule):
    rate: jax.Array = trainable_field()

    def __init__(self, **scales):
        super().__init__(**scales)
        self.rate = jnp.array([0.1])

    def __call__(self, t, inputs):
        return ReactionOutputs(
            SCL_modeled_ReactionOde_rates=self.rate * inputs.SCL_modeled_RMCs,
            SCL_modeled_Inflows_rates=jnp.zeros(0),
            SCL_modeled_Outflows_rates=jnp.zeros(0),
        )


def build_reaction_module(**kwargs):
    return CustomReaction(
        **{name: value for name, value in kwargs.items() if name.startswith("SCALE_")}
    )
"""


def _snapshot(directory: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in directory.rglob("*") if path.is_file()}


def test_dry_run_prints_tables_and_writes_nothing(tmp_path: Path, capsys):
    prepared = _write_prepared(tmp_path / "prepared.json")
    run_dir = tmp_path / "run"
    config = _write_config(tmp_path / "config.json", prepared=prepared, run_dir=run_dir)

    assert main(["train", "--config", str(config), "--dry-run"]) == 0

    out = capsys.readouterr().out
    for title in (
        "RateModule Structure",
        "UserLossModule Structure",
        "ReactionInputs Schema",
        "Scale Values",
    ):
        assert title in out
    assert not run_dir.exists()


def test_dry_run_ignores_and_keeps_a_completed_run(tmp_path: Path):
    prepared = _write_prepared(tmp_path / "prepared.json")
    run_dir = tmp_path / "run"
    config = _write_config(
        tmp_path / "config.json", prepared=prepared, run_dir=run_dir, epochs=2
    )
    assert main(["train", "--config", str(config)]) == 0
    before = _snapshot(run_dir)

    # A plain re-run is blocked by the re-run guard; a dry run is not.
    assert main(["train", "--config", str(config), "--dry-run"]) == 0
    assert _snapshot(run_dir) == before


@pytest.mark.parametrize("flag", [["--init-from", "elsewhere"], ["--overwrite"]])
def test_dry_run_rejects_flags_that_write(tmp_path: Path, flag: list[str]):
    prepared = _write_prepared(tmp_path / "prepared.json")
    run_dir = tmp_path / "run"
    config = _write_config(tmp_path / "config.json", prepared=prepared, run_dir=run_dir)

    assert main(["train", "--config", str(config), "--dry-run", *flag]) == 1
    assert not run_dir.exists()


def test_build_untrained_wrapper_uses_custom_hooks(tmp_path: Path):
    prepared = _write_prepared(tmp_path / "prepared.json")
    custom_py = tmp_path / "custom.py"
    custom_py.write_text(_CUSTOM_CODE, encoding="utf-8")
    config = _write_config(
        tmp_path / "config.json", prepared=prepared, run_dir=tmp_path / "run"
    )
    document = json.loads(config.read_text())
    document["custom_py"] = str(custom_py)
    config.write_text(json.dumps(document), encoding="utf-8")

    wrapper = hxt.build_untrained_wrapper(config)

    assert type(wrapper.reaction_module).__name__ == "CustomReaction"
    assert not (tmp_path / "run").exists()


def test_dry_run_of_a_seed_sweep_builds_its_first_seed(tmp_path: Path, monkeypatch):
    prepared = _write_prepared(tmp_path / "prepared.json")
    run_dir = tmp_path / "sweep"
    config = _write_config(tmp_path / "config.json", prepared=prepared, run_dir=run_dir)
    raw = json.loads(config.read_text())
    raw["train"]["seed"] = [4, 2]
    config.write_text(json.dumps(raw))
    seeds = []
    build = hxt.harness.prepare_training_for_run
    monkeypatch.setattr(
        "hybrax.train.harness.prepare_training_for_run",
        lambda collection, cfg, module: (
            seeds.append(cfg.train.seed) or build(collection, cfg, module)
        ),
    )

    assert main(["train", "--config", str(config), "--dry-run"]) == 0
    assert seeds == [4]
    assert not run_dir.exists()
