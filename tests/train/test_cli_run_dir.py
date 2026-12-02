from __future__ import annotations

import gc
import gzip
import json
import weakref
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

# Tiny single-process collection fixture (parametrizable biomass values).
from test_serialization import _collection

import hybrax.train
from hybrax.format.serialization import save_process_collection
from hybrax.train import cli as cli_module
from hybrax.train.cli import main
from hybrax.train.serialization import raw_hash


def _write_prepared(path: Path, biomass_values=(1.0, 0.8, 0.64)) -> Path:
    save_process_collection(_collection(biomass_values), path)
    return path


def _write_config(
    config_path: Path,
    *,
    prepared: Path,
    run_dir: Path,
    epochs: int = 4,
    every: float = 2.0,
    predictions: str = "parents",
) -> Path:
    config = {
        "data": {
            "prepared": str(prepared),
            "targets": ["biomass"],
            "target_source": "reactor_components",
        },
        "train": {"epochs": epochs, "learning_rate": 0.05, "seed": 0},
        "solver": {"max_steps": 2048},
        "checkpoint": {"every": every},
        "output": {"dir": str(run_dir), "predictions": predictions},
        "logging": {"decimals": 4},
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path


def test_train_cli_releases_collection_before_executor(tmp_path: Path, monkeypatch):
    prepared_path = _write_prepared(tmp_path / "prepared.json")
    config = _write_config(
        tmp_path / "config.json",
        prepared=prepared_path,
        run_dir=tmp_path / "run",
        epochs=1,
        predictions="none",
    )
    collection_ref = None

    def load_collection(_path):
        nonlocal collection_ref
        collection = _collection()
        collection_ref = weakref.ref(collection)
        return collection

    def execute(*_args, **_kwargs):
        gc.collect()
        assert collection_ref is not None
        assert collection_ref() is None
        return SimpleNamespace(
            mean_loss_by_step=(1.0,), updates_completed=1, trained_wrapper=object()
        )

    monkeypatch.setattr("hybrax.train.cli.load_process_collection", load_collection)
    monkeypatch.setattr("hybrax.train.cli.train_collection", execute)

    def evaluate(*_args, **kwargs):
        assert kwargs["prediction_process_names"] == ()
        return SimpleNamespace()

    monkeypatch.setattr("hybrax.train.cli.evaluate_trained_wrapper", evaluate)
    monkeypatch.setattr("hybrax.train.cli._write_train_results", lambda **_kwargs: None)
    monkeypatch.setattr("hybrax.train.cli._finalize_run_dir", lambda *_args: None)

    assert main(["train", "--config", str(config)]) == 0


def test_train_cli_produces_fair_run_dir_and_model_load(tmp_path: Path):
    prepared = _write_prepared(tmp_path / "prepared.json")
    run_dir = tmp_path / "run"
    config = _write_config(tmp_path / "config.json", prepared=prepared, run_dir=run_dir)

    assert main(["train", "--config", str(config)]) == 0

    # FAIR layout.
    assert (run_dir / "config.json").is_file()
    assert (run_dir / "metrics.csv").is_file()
    assert (run_dir / "predictions.csv").is_file()
    assert (run_dir / "model" / "params.eqx").is_file()
    assert (run_dir / "checkpoints" / "latest").is_symlink()
    # each checkpoint is self-contained (config + prepared bundled; custom.py too
    # when the run has one)
    latest = (run_dir / "checkpoints" / "latest").resolve()
    for fname in ("config.json", "prepared.json.gz", "params.eqx"):
        assert (latest / fname).is_file(), fname

    doc = json.loads((run_dir / "config.json").read_text())
    assert doc["status"] == "complete"
    assert doc["updates_completed"] == 4
    assert doc["inputs"]["prepared_input"]["content_hash"].startswith("sha256:")
    assert doc["inputs"]["prepared_input"]["raw_hash"] == raw_hash(
        run_dir / "prepared.json.gz"
    )
    assert "jax" in doc["environment"]

    # model_load reconstructs from the run dir alone: prepared data is bundled.
    assert (run_dir / "prepared.json.gz").is_file()
    prepared.unlink()
    wrapper, config = hybrax.train.model_load(run_dir)
    assert wrapper is not None
    assert config.train.epochs == 4
    # Without the bundled copy, the recorded path is used; a re-prepared
    # (byte-different but identical) prepared.json still loads.
    (run_dir / "prepared.json.gz").unlink()
    _write_prepared(prepared)
    hybrax.train.model_load(run_dir)


def test_train_cli_compresses_prepared_data_once(tmp_path: Path, monkeypatch):
    prepared = _write_prepared(tmp_path / "prepared.json")
    run_dir = tmp_path / "run"
    config = _write_config(
        tmp_path / "config.json",
        prepared=prepared,
        run_dir=run_dir,
        epochs=2,
        every=1,
        predictions="none",
    )
    gzip_open = gzip.open
    compressed = []

    def record_gzip_open(filename, mode="rb", *args, **kwargs):
        if "w" in mode:
            compressed.append(Path(filename))
        return gzip_open(filename, mode, *args, **kwargs)

    monkeypatch.setattr(gzip, "open", record_gzip_open)

    assert main(["train", "--config", str(config)]) == 0

    assert compressed == [run_dir / "prepared.json.gz"]
    bundles = list((run_dir / "checkpoints").glob("step_*/prepared.json.gz"))
    assert len(bundles) == 2
    assert all(
        gzip.decompress(bundle.read_bytes()) == prepared.read_bytes()
        for bundle in bundles
    )


def test_train_cli_stops_when_prepared_changes_while_starting(
    tmp_path: Path, monkeypatch, capsys
):
    """The recorded raw hash must describe the bytes the run trained on."""
    prepared = _write_prepared(tmp_path / "prepared.json")
    config = _write_config(
        tmp_path / "config.json", prepared=prepared, run_dir=tmp_path / "run"
    )
    load = cli_module.load_process_collection

    def load_then_replace(path):
        collection = load(path)
        _write_prepared(prepared, biomass_values=(2.0, 0.8, 0.64))
        return collection

    monkeypatch.setattr(cli_module, "load_process_collection", load_then_replace)
    monkeypatch.setattr(
        cli_module,
        "train_collection",
        lambda *_args, **_kwargs: pytest.fail("trained on a replaced input"),
    )

    assert main(["train", "--config", str(config)]) == 1
    assert "changed while the run started" in capsys.readouterr().err


def test_train_cli_accepts_prepared_already_in_run_dir(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    prepared = _write_prepared(run_dir / "prepared.json.gz")
    config = _write_config(
        tmp_path / "config.json", prepared=prepared, run_dir=run_dir, epochs=1
    )

    assert main(["train", "--config", str(config)]) == 0
    hybrax.train.model_load(run_dir)


def test_train_cli_rerun_guard_and_overwrite(tmp_path: Path):
    prepared = _write_prepared(tmp_path / "prepared.json")
    run_dir = tmp_path / "run"
    config = _write_config(tmp_path / "config.json", prepared=prepared, run_dir=run_dir)

    assert main(["train", "--config", str(config)]) == 0
    # A completed run blocks a plain re-run ...
    assert main(["train", "--config", str(config)]) == 1

    checkpoints = run_dir / "checkpoints"
    assert (checkpoints / "step_00004").is_dir()
    (checkpoints / "best").symlink_to("step_00004")
    (run_dir / "obsolete.txt").write_text("old run", encoding="utf-8")

    # ... but --overwrite starts a clean, shorter run.
    _write_config(
        config,
        prepared=prepared,
        run_dir=run_dir,
        epochs=2,
        every=2.0,
    )
    assert main(["train", "--config", str(config), "--overwrite"]) == 0
    assert {path.name for path in checkpoints.iterdir()} == {
        "latest",
        "step_00002",
    }
    assert not (run_dir / "obsolete.txt").exists()


def test_train_overwrite_rejects_inputs_inside_output_dir(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    prepared = _write_prepared(tmp_path / "prepared.json")
    config = _write_config(
        run_dir / "source-config.json",
        prepared=prepared,
        run_dir=run_dir,
    )

    with pytest.raises(ValueError, match="contains input file"):
        main(["train", "--config", str(config), "--overwrite"])
    assert config.is_file()


def test_train_cli_has_no_steps_override():
    with pytest.raises(SystemExit):
        main(["train", "--config", "config.json", "--steps", "2"])


def test_train_cli_epochs_override_takes_effect(tmp_path: Path):
    prepared = _write_prepared(tmp_path / "prepared.json")
    run_dir = tmp_path / "run"
    # Config says epochs=4, but the CLI override below asks for 2. batch_size is
    # unset, so batches_per_epoch == 1 and updates_completed == epochs directly;
    # if the override were silently ignored, this run would produce 4 updates
    # and the assertions below would fail.
    config = _write_config(
        tmp_path / "config.json", prepared=prepared, run_dir=run_dir, epochs=4
    )

    assert main(["train", "--config", str(config), "--epochs", "2"]) == 0

    doc = json.loads((run_dir / "config.json").read_text())
    assert doc["updates_completed"] == 2

    _wrapper, config = hybrax.train.model_load(run_dir)
    assert config.train.epochs == 2


def test_model_reload_refreshes_without_reading_prepared(tmp_path: Path, monkeypatch):
    prepared = _write_prepared(tmp_path / "prepared.json")
    run_dir = tmp_path / "run"
    config = _write_config(tmp_path / "config.json", prepared=prepared, run_dir=run_dir)
    assert main(["train", "--config", str(config)]) == 0

    wrapper, _config = hybrax.train.model_load(run_dir)

    # model_reload is the lightweight path: it must NOT re-read the dataset.
    import hybrax.train.serialization as S

    def _boom(*_a, **_k):
        raise AssertionError("model_reload must not load the collection")

    monkeypatch.setattr(S, "load_process_collection", _boom)
    refreshed, config = hybrax.train.model_reload(run_dir, wrapper)
    assert refreshed is not None
    # Same 2-tuple shape as model_load, so the two are interchangeable.
    assert config.train.epochs == 4
    # A named checkpoint is addressed by its path, not a selector string.
    hybrax.train.model_reload(run_dir / "checkpoints" / "latest", wrapper)


def test_model_load_integrity_guard_on_content_change(tmp_path: Path):
    prepared = _write_prepared(tmp_path / "prepared.json")
    run_dir = tmp_path / "run"
    config = _write_config(tmp_path / "config.json", prepared=prepared, run_dir=run_dir)
    assert main(["train", "--config", str(config)]) == 0

    # Tamper the bundled prepared *content* → content_hash mismatch → hard error.
    _write_prepared(run_dir / "prepared.json.gz", biomass_values=(2.0, 1.5, 1.0))
    with pytest.raises(ValueError, match="differs"):
        hybrax.train.model_load(run_dir)
    # Same for the recorded path once the bundled copy is gone.
    (run_dir / "prepared.json.gz").unlink()
    _write_prepared(prepared, biomass_values=(2.0, 1.5, 1.0))
    with pytest.raises(ValueError, match="differs"):
        hybrax.train.model_load(run_dir)


def test_train_cli_info_logs_reach_output_by_default(tmp_path: Path, capsys):
    # Regression test: hybrax.format._logging used to call a bare
    # logging.basicConfig() at import time, which made the CLI's own
    # basicConfig(level=INFO) a silent no-op (root already had a handler) and
    # suppressed every RunLogger.info(...) call (per-step table, "run start",
    # epoch summaries) regardless of --log-level.
    prepared = _write_prepared(tmp_path / "prepared.json")
    run_dir = tmp_path / "run"
    config = _write_config(
        tmp_path / "config.json", prepared=prepared, run_dir=run_dir, epochs=1
    )

    assert main(["train", "--config", str(config)]) == 0

    assert "run start" in capsys.readouterr().err


def test_train_retention_rejects_old_checkpoints_before_loading_data(
    tmp_path, monkeypatch, capsys
):
    run = tmp_path / "failed-run"
    old = run / "checkpoints" / "step_00010"
    old.mkdir(parents=True)
    marker = old / "params.eqx"
    marker.write_text("preserve previous attempt")
    config = _write_config(
        tmp_path / "config.json", prepared=tmp_path / "missing.json", run_dir=run
    )
    data = json.loads(config.read_text())
    data["checkpoint"]["keep_best"] = 0
    config.write_text(json.dumps(data))
    prior_metadata = json.dumps(
        {
            "config": data,
            "status": "failed",
            "error": {"type": "RuntimeError", "message": "previous failure"},
        }
    )
    run_config = run / "config.json"
    run_config.write_text(prior_metadata)
    monkeypatch.setattr(
        "hybrax.train.cli.load_process_collection",
        lambda *_: pytest.fail("loaded data before retention guard"),
    )
    assert main(["train", "--config", str(config)]) == 1
    assert "--overwrite" in capsys.readouterr().err
    assert marker.read_text() == "preserve previous attempt"
    assert run_config.read_text() == prior_metadata


def test_train_holdout_split_survives_loading_and_appears_in_results(tmp_path):
    prepared = tmp_path / "prepared.json"
    save_process_collection(_collection(n_processes=2), prepared)
    run = tmp_path / "run"
    config = _write_config(
        tmp_path / "train.json",
        prepared=prepared,
        run_dir=run,
        epochs=1,
        every=1,
        predictions="none",
    )
    data = json.loads(config.read_text())
    data["train"]["holdout_processes"] = ["p2"]
    data["checkpoint"].update(keep_best=1, select_by="holdout_loss")
    config.write_text(json.dumps(data))
    assert main(["train", "--config", str(config)]) == 0
    _, loaded = hybrax.train.model_load(run)
    assert loaded.data.processes == ("p1",)
    _, checkpoint = hybrax.train.model_load(run / "checkpoints" / "latest")
    assert checkpoint.data.processes == ("p1",)
    rows = pd.read_csv(run / "losses.csv")
    assert rows.set_index("process").loc["p2", "split"] == "holdout"
    assert rows.set_index("process").loc["p1", "split"] == "train"


# ---------------------------------------------------------------------------
# Seed sweeps
# ---------------------------------------------------------------------------


def _write_sweep_config(tmp_path: Path, seeds, **kwargs) -> Path:
    prepared = _write_prepared(tmp_path / "prepared.json")
    config = _write_config(
        tmp_path / "config.json",
        prepared=prepared,
        run_dir=tmp_path / "sweep",
        **kwargs,
    )
    raw = json.loads(config.read_text())
    raw["train"]["seed"] = seeds
    raw["parallel"] = {"runs": 2}
    config.write_text(json.dumps(raw), encoding="utf-8")
    return config


def test_train_seed_sweep_trains_one_normal_run_per_seed(tmp_path: Path):
    config = _write_sweep_config(tmp_path, [3, 5], epochs=2, predictions="none")
    sweep = tmp_path / "sweep"

    assert main(["train", "--config", str(config), "--epochs", "1"]) == 0

    record = json.loads((sweep / "config.json").read_text())
    assert record["status"] == "complete"
    assert record["config"]["train"]["seed"] == [3, 5]
    bundle = json.loads((sweep / "train-config.json").read_text())
    assert bundle["train"]["seed"] == [3, 5]
    assert bundle["train"]["epochs"] == 1
    assert bundle["output"]["dir"] == "."
    # Every seed trains on the sweep's own copy of the prepared data.
    assert bundle["data"]["prepared"] == "prepared.json.gz"
    assert sorted(p.name for p in sweep.iterdir()) == [
        "config.json",
        "prepared.json.gz",
        "seed_3",
        "seed_5",
        "train-config.json",
    ]
    params = []
    for seed in (3, 5):
        run_dir = sweep / f"seed_{seed}"
        doc = json.loads((run_dir / "config.json").read_text())
        assert doc["status"] == "complete"
        assert doc["updates_completed"] == 1
        assert doc["config"]["train"]["seed"] == seed
        assert doc["config"]["output"]["dir"] == str(run_dir.resolve())
        assert doc["inputs"]["prepared_input"]["path"] == str(
            (sweep / "prepared.json.gz").resolve()
        )
        _wrapper, run_config = hybrax.train.model_load(run_dir)
        assert run_config.train.seed == seed
        params.append((run_dir / "model" / "params.eqx").read_bytes())
    assert params[0] != params[1]


def _fake_seed_runs(monkeypatch, *, complete, fail=False):
    """Stub the job pool: mark `complete` seeds done, leave a partial dir else."""
    calls = []

    def run_pool(jobs, parallel):
        calls.append(jobs)
        for job in jobs:
            run_dir = Path(job.cmd[job.cmd.index("--config") + 1]).parent / job.label
            run_dir.mkdir()
            status = "complete" if job.label in complete else "running"
            (run_dir / "config.json").write_text(json.dumps({"status": status}))
        if fail:
            raise RuntimeError("job(s) failed")

    monkeypatch.setattr(cli_module, "run_job_pool", run_pool)
    return calls


def test_train_sweep_resume_reruns_only_incomplete_seeds(tmp_path: Path, monkeypatch):
    source = tmp_path / "source"
    source_config = _write_config(
        tmp_path / "source.json",
        prepared=_write_prepared(tmp_path / "source-prepared.json"),
        run_dir=source,
        epochs=1,
        predictions="none",
    )
    assert main(["train", "--config", str(source_config)]) == 0
    config = _write_sweep_config(tmp_path, [3, 5, 8])
    sweep = tmp_path / "sweep"
    calls = _fake_seed_runs(monkeypatch, complete={"seed_3"}, fail=True)

    with pytest.raises(RuntimeError, match="failed"):
        main(["train", "--config", str(config), "--init-from", str(source)])

    record = json.loads((sweep / "config.json").read_text())
    assert record["status"] == "failed"
    init = str((source / "model" / "params.eqx").resolve())
    assert record["inputs"]["init_checkpoint"]["path"] == init
    # Every seed starts from the sweep's own copy of the checkpoint.
    bundled_init = sweep / "init-checkpoint"
    params = source / "model" / "params.eqx"
    assert (bundled_init / "params.eqx").read_bytes() == params.read_bytes()
    first = calls[0]
    assert [job.label for job in first] == ["seed_3", "seed_5", "seed_8"]
    assert first[1].cmd[-6:] == [
        "--seed",
        "5",
        "--log-level",
        "INFO",
        "--init-from",
        str(bundled_init),
    ]
    (sweep / "seed_5" / "partial").write_text("stale")

    calls = _fake_seed_runs(monkeypatch, complete={"seed_5", "seed_8"})
    params.unlink()  # the original no longer matters
    for name in ("init-checkpoint/params.eqx", "prepared.json.gz"):
        bundled = sweep / name
        original = bundled.read_bytes()
        bundled.write_bytes(original + b"changed")
        assert main(["train", "--resume", str(sweep)]) == 1  # bundle changed
        assert calls == []
        bundled.write_bytes(original)
    assert main(["train", "--resume", str(sweep)]) == 0

    assert [job.label for job in calls[0]] == ["seed_5", "seed_8"]
    assert calls[0][0].cmd[-6:] == [
        "--seed",
        "5",
        "--log-level",
        "INFO",
        "--init-from",
        str(bundled_init),
    ]
    record = json.loads((sweep / "config.json").read_text())
    assert record["status"] == "complete"
    assert not (sweep / "seed_5" / "partial").exists()


def test_train_sweep_claims_a_new_output_dir(tmp_path: Path, monkeypatch):
    config = _write_sweep_config(tmp_path, [3])
    (tmp_path / "sweep").mkdir()
    _fake_seed_runs(monkeypatch, complete={"seed_3"})

    assert main(["train", "--config", str(config)]) == 1  # even an empty one
    (tmp_path / "sweep" / "old").write_text("x")
    assert main(["train", "--config", str(config), "--overwrite"]) == 0
    assert not (tmp_path / "sweep" / "old").exists()


@pytest.mark.parametrize(
    "extra", [["--epochs", "2"], ["--overwrite"], ["--config", "x.json"]]
)
def test_train_resume_takes_no_other_options(tmp_path: Path, extra):
    assert main(["train", "--resume", str(tmp_path), *extra]) == 1


def test_train_resume_only_continues_seed_sweeps(tmp_path: Path):
    prepared = _write_prepared(tmp_path / "prepared.json")
    run_dir = tmp_path / "run"
    config = _write_config(
        tmp_path / "config.json", prepared=prepared, run_dir=run_dir, epochs=1
    )
    assert main(["train", "--config", str(config)]) == 0
    assert main(["train", "--resume", str(run_dir)]) == 1
    # A single-seed config named like a sweep bundle is no sweep either.
    raw = json.loads(config.read_text())
    raw["output"]["dir"] = "."
    (run_dir / "train-config.json").write_text(json.dumps(raw))
    assert main(["train", "--resume", str(run_dir)]) == 1


def test_train_seed_flag_needs_a_seed_sweep(tmp_path: Path):
    prepared = _write_prepared(tmp_path / "prepared.json")
    config = _write_config(
        tmp_path / "config.json", prepared=prepared, run_dir=tmp_path / "run"
    )

    assert main(["train", "--config", str(config), "--seed", "4"]) == 1
    assert not (tmp_path / "run").exists()


def test_train_epochs_override_must_be_positive():
    with pytest.raises(SystemExit):
        main(["train", "--config", "config.json", "--epochs", "0"])


def test_loo_seed_sweep_runs_each_seed_as_a_loo_run(tmp_path: Path):
    prepared = tmp_path / "prepared.json"
    save_process_collection(_collection(n_processes=2), prepared)
    config = _write_config(
        tmp_path / "config.json",
        prepared=prepared,
        run_dir=tmp_path / "sweep",
        epochs=1,
        predictions="none",
    )
    raw = json.loads(config.read_text())
    raw["train"]["seed"] = [3, 5]
    raw["parallel"] = {"runs": 4}
    config.write_text(json.dumps(raw), encoding="utf-8")
    sweep = tmp_path / "sweep"

    assert main(["loo", "--config", str(config)]) == 0

    record = json.loads((sweep / "config.json").read_text())
    assert record["status"] == "complete"
    assert record["n_folds"] == 2
    assert set(record["aggregates"]) == {"seed_3", "seed_5"}
    assert (sweep / "runtime-artifact").is_dir()
    for seed in (3, 5):
        run_dir = sweep / f"seed_{seed}"
        assert json.loads((run_dir / "loo_aggregate.json").read_text())["seed"] == seed
        for fold_dir in (run_dir / "folds").iterdir():
            doc = json.loads((fold_dir / "config.json").read_text())
            assert doc["status"] == "complete"
            assert doc["config"]["train"]["seed"] == seed
            hybrax.train.model_load(fold_dir)

    # forward expands the sweep into its 2 seeds x 2 folds and averages them.
    forward_config = tmp_path / "forward.json"
    forward_config.write_text(
        json.dumps(
            {
                "models": [{"path": str(sweep), "checkpoint": "latest"}],
                "data": {"prepared": str(prepared)},
                "output": {"predictions": "parents"},
            }
        )
    )
    assert main(["forward", "--config", str(forward_config)]) == 0
    members = sorted(p.name for p in (sweep / "forward" / "models").iterdir())
    assert members == [
        f"sweep_seed_{seed}_{fold}" for seed in (3, 5) for fold in ("p1", "p2")
    ]
    assert (sweep / "forward" / "predictions_std.csv").is_file()


def test_train_sweep_checks_init_from_before_overwriting(tmp_path: Path, monkeypatch):
    source = tmp_path / "source"
    source_config = _write_config(
        tmp_path / "source.json",
        prepared=_write_prepared(tmp_path / "source-prepared.json"),
        run_dir=source,
        epochs=1,
        predictions="none",
    )
    assert main(["train", "--config", str(source_config)]) == 0
    config = _write_sweep_config(tmp_path, [3])
    (tmp_path / "sweep").mkdir()
    (tmp_path / "sweep" / "old").write_text("keep")

    def reject(*_args):
        raise ValueError("incompatible checkpoint")

    monkeypatch.setattr(cli_module, "validate_initial_checkpoint", reject)
    with pytest.raises(ValueError, match="incompatible"):
        main(
            [
                "train",
                "--config",
                str(config),
                "--overwrite",
                "--init-from",
                str(source),
            ]
        )
    assert (tmp_path / "sweep" / "old").read_text() == "keep"


def test_train_sweep_starts_every_seed_from_a_step_checkpoint(tmp_path: Path):
    source = tmp_path / "source"
    source_config = _write_config(
        tmp_path / "source.json",
        prepared=_write_prepared(tmp_path / "source-prepared.json"),
        run_dir=source,
        epochs=2,
        every=1.0,
        predictions="none",
    )
    assert main(["train", "--config", str(source_config)]) == 0
    step = next(source.glob("checkpoints/step_*"))
    config = _write_sweep_config(tmp_path, [3, 5], epochs=1, predictions="none")

    assert main(["train", "--config", str(config), "--init-from", str(step)]) == 0

    state = json.loads((step / "train_state.json").read_text())
    for seed in (3, 5):
        doc = json.loads(
            (tmp_path / "sweep" / f"seed_{seed}" / "config.json").read_text()
        )
        assert doc["status"] == "complete"
        assert doc["inputs"]["init_checkpoint"]["step"] == state["step"]


@pytest.mark.parametrize("broken", ["custom", "prepared"])
def test_train_sweep_checks_its_inputs_before_overwriting(
    tmp_path: Path, monkeypatch, broken
):
    config = _write_sweep_config(tmp_path, [3, 5])
    raw = json.loads(config.read_text())
    if broken == "custom":
        (tmp_path / "custom.py").write_text(
            "def get_custom_config(raw, config):\n"
            "    if config.train.seed == 5:\n"
            "        raise TypeError('bad custom for seed 5')\n"
            "    return raw\n"
        )
        raw["custom_py"] = "custom.py"
    else:
        raw["data"]["prepared"] = str(tmp_path / "missing.json")
    config.write_text(json.dumps(raw))
    (tmp_path / "sweep").mkdir()
    (tmp_path / "sweep" / "old").write_text("keep")

    with pytest.raises((TypeError, FileNotFoundError)):
        main(["train", "--config", str(config), "--overwrite"])
    assert (tmp_path / "sweep" / "old").read_text() == "keep"


def test_train_resume_checks_the_bundle_before_importing_it(
    tmp_path: Path, monkeypatch
):
    config = _write_sweep_config(tmp_path, [3])
    raw = json.loads(config.read_text())
    (tmp_path / "custom.py").write_text("VALUE = 1\n")
    raw["custom_py"] = "custom.py"
    config.write_text(json.dumps(raw))
    _fake_seed_runs(monkeypatch, complete=set())
    assert main(["train", "--config", str(config)]) == 0
    bundled = tmp_path / "sweep" / "custom.py"
    bundled.write_text("raise RuntimeError('must not be imported')\n")

    assert main(["train", "--resume", str(tmp_path / "sweep")]) == 1
