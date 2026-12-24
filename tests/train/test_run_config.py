from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from hybrax.train.harness import train_harness_config_from_run_config
from hybrax.train.run_config import (
    DefaultCustomConfig,
    ForwardRunConfig,
    ParallelConfig,
    RunConfig,
    TrainConfig,
    load_loo_config,
    load_prepare_config,
    load_train_config,
    run_seeds,
    sweep_member,
)
from hybrax.train.serialization import read_run_config_json


def _write_json(path: Path, data: object) -> Path:
    path.write_text(json.dumps(data))
    return path


def test_config_accepts_comments_without_preprocessing(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        "// training input\n"
        "{\n"
        "  // paths are resolved from this file\n"
        '  "data": {"prepared": "prepared.json"},\n'
        '  "custom": {"url": "https://example.com/data",\n'
        '             "note": "before\u2028//must-stay\u2028after"}\n'
        "}\n"
        "// final comment",
        encoding="utf-8",
    )

    loaded = load_train_config(config_path)

    assert loaded.config.data is not None
    assert loaded.config.custom.url == "https://example.com/data"
    assert loaded.config.custom.note == "before\u2028//must-stay\u2028after"


@pytest.mark.parametrize(
    "document",
    [
        '{"data": {"prepared": "prepared.json"} // inline\n}',
        '{/* block comment */ "data": {"prepared": "prepared.json"}}',
    ],
)
def test_config_accepts_inline_and_block_comments(
    tmp_path: Path, document: str
) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(document, encoding="utf-8")

    assert load_train_config(config_path).config.data is not None


def test_unknown_top_level_keys_fail(tmp_path: Path) -> None:
    config_path = _write_json(
        tmp_path / "config.json",
        {"data": {"prepared": "prepared.json"}, "typo": 1},
    )

    with pytest.raises(ValueError, match="unknown top-level"):
        load_train_config(config_path)


def test_unknown_keys_in_command_relevant_typed_sections_fail(tmp_path: Path) -> None:
    config_path = _write_json(
        tmp_path / "config.json",
        {"data": {"prepared": "prepared.json", "typo": 1}},
    )

    with pytest.raises(ValidationError) as exc_info:
        load_train_config(config_path)

    assert "data.typo" in str(exc_info.value)


def test_command_specific_validation_ignores_irrelevant_known_sections(
    tmp_path: Path,
) -> None:
    config_path = _write_json(
        tmp_path / "config.json",
        {
            "prepare": {"raw_input": "raw.json"},
            "data": {"prepared": "prepared.json", "typo": 1},
        },
    )

    loaded = load_prepare_config(config_path)

    assert loaded.config.prepare is not None
    assert loaded.config.data is None


def test_train_validation_ignores_irrelevant_prepare_section(tmp_path: Path) -> None:
    config_path = _write_json(
        tmp_path / "config.json",
        {
            "data": {"prepared": "prepared.json"},
            "prepare": {"raw_input": "raw.json", "typo": 1},
        },
    )

    loaded = load_train_config(config_path)

    assert loaded.config.data is not None
    assert loaded.config.prepare is None


def test_bad_typed_path_values_fail_with_pydantic_location(tmp_path: Path) -> None:
    config_path = _write_json(
        tmp_path / "config.json",
        {"data": {"prepared": 123}},
    )

    with pytest.raises(ValidationError) as exc_info:
        load_train_config(config_path)

    assert "data.prepared" in str(exc_info.value)


def test_custom_must_be_object_or_null(tmp_path: Path) -> None:
    config_path = _write_json(
        tmp_path / "config.json",
        {"data": {"prepared": "prepared.json"}, "custom": []},
    )

    with pytest.raises(TypeError, match="custom section"):
        load_train_config(config_path)


@pytest.mark.parametrize("custom_value", [None, pytest.param("absent", id="absent")])
def test_absent_or_null_custom_resolves_to_none(
    tmp_path: Path, custom_value: object
) -> None:
    raw: dict[str, object] = {"data": {"prepared": "prepared.json"}}
    if custom_value != "absent":
        raw["custom"] = custom_value
    config_path = _write_json(tmp_path / "config.json", raw)

    loaded = load_train_config(config_path)

    assert loaded.config.custom is None


def test_object_custom_uses_permissive_default_custom_config(tmp_path: Path) -> None:
    config_path = _write_json(
        tmp_path / "config.json",
        {"data": {"prepared": "prepared.json"}, "custom": {"alpha": 2}},
    )

    loaded = load_train_config(config_path)

    assert isinstance(loaded.config.custom, DefaultCustomConfig)
    assert loaded.config.custom.alpha == 2


def test_get_custom_config_hook_return_is_stored(tmp_path: Path) -> None:
    custom_py = tmp_path / "custom.py"
    custom_py.write_text(
        "def get_custom_config(raw_custom, config):\n"
        "    assert config.custom is None\n"
        "    return {'raw': raw_custom, 'prepared': config.data.prepared}\n"
    )
    config_path = _write_json(
        tmp_path / "config.json",
        {
            "data": {"prepared": "prepared.json"},
            "custom_py": "custom.py",
            "custom": {"alpha": 2},
        },
    )

    loaded = load_train_config(config_path)

    assert loaded.config.custom == {
        "raw": {"alpha": 2},
        "prepared": tmp_path / "prepared.json",
    }


def test_prepare_get_custom_config_hook_receives_prepare_config(tmp_path: Path) -> None:
    custom_py = tmp_path / "custom.py"
    custom_py.write_text(
        "def get_custom_config(raw_custom, config):\n"
        "    assert config.custom is None\n"
        "    return {'raw': raw_custom, 'raw_input': config.prepare.raw_input}\n"
    )
    config_path = _write_json(
        tmp_path / "config.json",
        {
            "prepare": {"raw_input": "raw.json"},
            "custom_py": "custom.py",
            "custom": {},
        },
    )

    loaded = load_prepare_config(config_path)

    assert loaded.config.custom == {"raw": {}, "raw_input": tmp_path / "raw.json"}


def test_reresolve_custom_rewraps_dict_for_attribute_access():
    """A custom section reconstructed from config.json comes back as a raw dict;
    reresolve_custom re-wraps it so hooks can use attribute access (the
    resume/load_run/forward path that crashed with
    'dict object has no attribute target_loss_weights')."""
    from hybrax.train.run_config import RunConfig, reresolve_custom

    cfg = RunConfig.model_validate(
        {
            "data": {"prepared": "prepared.json"},
            "custom": {"target_loss_weights": {"biomass": 10.0}},
        }
    )
    assert isinstance(cfg.custom, dict)  # raw after JSON round-trip
    resolved = reresolve_custom(cfg, None)  # no module -> DefaultCustomConfig
    assert resolved.custom.target_loss_weights == {"biomass": 10.0}
    # No-op when there is nothing to resolve.
    none_cfg = RunConfig.model_validate({"data": {"prepared": "p"}})
    assert reresolve_custom(none_cfg, None).custom is None


def test_relative_typed_paths_resolve_relative_to_config_parent(
    tmp_path: Path,
) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    custom_py = config_dir / "custom.py"
    custom_py.write_text("VALUE = 1\n")
    config_path = _write_json(
        config_dir / "config.json",
        {
            "data": {"prepared": "../data/prepared.json"},
            "prepare": {"raw_input": "raw/input.json"},
            "custom_py": "custom.py",
            "custom": {"path": "not/resolved"},
        },
    )

    train_loaded = load_train_config(config_path)
    prepare_loaded = load_prepare_config(config_path)

    assert train_loaded.config.data is not None
    assert train_loaded.config.data.prepared == tmp_path / "data" / "prepared.json"
    assert train_loaded.config.custom_py == custom_py
    assert train_loaded.config.custom.path == "not/resolved"
    assert prepare_loaded.config.prepare is not None
    assert prepare_loaded.config.prepare.raw_input == config_dir / "raw" / "input.json"


@pytest.mark.parametrize(
    ("command", "parallel", "exported", "seen"),
    [
        ("train", {}, None, "1"),
        ("loo", {"xla_threads": 3}, None, "3"),
        ("train", {"xla_threads": None}, None, None),
        ("train", {"xla_threads": 3}, "8", "8"),
        ("prepare", {}, None, None),
    ],
)
def test_xla_threads_reach_custom_py(
    tmp_path: Path, monkeypatch, command, parallel, exported, seen
) -> None:
    # custom.py may start JAX at import, so the limit must be set before it loads.
    # setenv first, so teardown also removes a value the loader sets.
    monkeypatch.setenv("PJRT_NPROC", exported or "")
    if exported is None:
        monkeypatch.delenv("PJRT_NPROC")
    (tmp_path / "custom.py").write_text(
        "import os\nSEEN = os.environ.get('PJRT_NPROC')\n"
    )
    config_path = _write_json(
        tmp_path / "config.json",
        {
            "data": {"prepared": "prepared.json"},
            "prepare": {"raw_input": "raw.json"},
            "custom_py": "custom.py",
            "parallel": parallel,
        },
    )
    loader = {
        "train": load_train_config,
        "loo": load_loo_config,
        "prepare": load_prepare_config,
    }[command]

    assert loader(config_path).custom_module.SEEN == seen


def test_saved_run_config_drops_legacy_keys(tmp_path: Path) -> None:
    path = _write_json(
        tmp_path / "config.json",
        {
            "config": {
                "train": {"devices": "max", "workers": 4, "batch_seed": 7, "epochs": 3},
                "loo": {
                    "parallel_folds": 2,
                    "devices_per_fold": 2,
                    "workers_per_fold": 2,
                    "cpus_per_fold": 2,
                },
            }
        },
    )

    config, _ = read_run_config_json(path)

    assert config.train.epochs == 3
    assert config.parallel == ParallelConfig()


def test_custom_py_hash_and_null(tmp_path: Path) -> None:
    custom_py = tmp_path / "custom.py"
    custom_source = b"VALUE = 1\n"
    custom_py.write_bytes(custom_source)
    with_custom_path = _write_json(
        tmp_path / "with_custom.json",
        {"data": {"prepared": "prepared.json"}, "custom_py": "custom.py"},
    )
    without_custom_path = _write_json(
        tmp_path / "without_custom.json",
        {"data": {"prepared": "prepared.json"}, "custom_py": None},
    )

    with_custom = load_train_config(with_custom_path)
    without_custom = load_train_config(without_custom_path)

    assert with_custom.custom_module is not None
    assert with_custom.custom_py_sha256 == hashlib.sha256(custom_source).hexdigest()
    assert without_custom.custom_module is None
    assert without_custom.custom_py_sha256 is None


def test_train_typed_fields_resolve_from_config(tmp_path: Path) -> None:
    config_path = _write_json(
        tmp_path / "config.json",
        {
            "data": {
                "prepared": "prepared.json",
                "processes": ["p1", "p2"],
                "targets": ["X", "P"],
                "target_source": "reactor_components",
            },
            "train": {
                "epochs": 7,
                "seed": 12,
                "optimizer": "sgd",
                "learning_rate": 0.02,
                "grad_clip_norm": 3.0,
                "batch_size": 4,
                "microbatch_size": 2,
                "shuffle": False,
                "allow_stateful_models": True,
            },
            "solver": {
                "max_steps": 250000,
                "rtol": 1e-4,
                "atol": 1e-6,
                "jump_ts": False,
            },
        },
    )

    loaded = load_train_config(config_path)
    config = loaded.config

    assert config.data is not None
    assert config.data.prepared == tmp_path / "prepared.json"
    assert config.data.processes == ("p1", "p2")
    assert config.data.targets == ("X", "P")
    assert config.data.target_source == "reactor_components"
    assert config.train.epochs == 7
    assert config.train.seed == 12
    assert config.train.optimizer == "sgd"
    assert config.train.learning_rate == 0.02
    assert config.train.grad_clip_norm == 3.0
    assert config.train.batch_size == 4
    assert config.train.microbatch_size == 2
    harness = train_harness_config_from_run_config(config, run_dir=tmp_path)
    assert harness.microbatch_size == 2
    assert RunConfig.model_validate_json(config.model_dump_json()).train == config.train
    assert config.train.shuffle is False
    assert config.train.allow_stateful_models is True
    assert config.solver.max_steps == 250000
    assert config.solver.rtol == 1e-4
    assert config.solver.atol == 1e-6
    assert config.solver.jump_ts is False


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("width", [None, 1])
def test_microbatch_requires_configured_single_worker(workers, width):
    config = {
        "train": {"microbatch_size": width},
        "parallel": {"workers_per_run": workers},
    }
    if width is not None and workers != 1:
        with pytest.raises(ValidationError, match="parallel.workers_per_run=1"):
            RunConfig.model_validate(config)
    else:
        config = RunConfig.model_validate(config)
        assert config.parallel.workers_per_run == workers
        assert config.train.microbatch_size == width


@pytest.mark.parametrize("width", [0, -1])
def test_microbatch_size_must_be_positive(width):
    with pytest.raises(ValidationError, match="microbatch_size"):
        RunConfig.model_validate({"train": {"microbatch_size": width}})


@pytest.mark.parametrize(
    "section",
    [
        {"train": {"steps": 1}},
        {"logging": {"every": 1}},
        {"logging": {"header_every": 1}},
        {"checkpoint": {"keep": "all"}},
        {"loo": {"monitor_every": 1}},
    ],
)
def test_removed_training_cadence_fields_are_rejected(section):
    with pytest.raises(ValueError):
        RunConfig.model_validate(section)


def test_prediction_exports_default_to_none():
    assert RunConfig().output.predictions == "none"
    forward_output = ForwardRunConfig(models=("model",)).output
    assert forward_output.predictions == "none"
    assert not forward_output.plots


def test_forward_plots_require_prediction_exports():
    with pytest.raises(
        ValidationError,
        match="output.plots requires output.predictions to be parents or all",
    ):
        ForwardRunConfig(models=("model",), output={"plots": True})

    config = ForwardRunConfig(
        models=("model",),
        output={"predictions": "parents", "plots": True},
    )
    assert config.output.plots


def test_checkpoint_config_defaults_to_bundled_prepared_data_and_accepts_opt_out():
    assert RunConfig().checkpoint.every is None
    assert RunConfig().checkpoint.bundle_prepared
    assert (
        RunConfig.model_validate({"checkpoint": {"every": None}}).checkpoint.every
        is None
    )
    assert RunConfig.model_validate({"checkpoint": {"every": 5}}).checkpoint.every == 5
    assert not RunConfig.model_validate(
        {"checkpoint": {"bundle_prepared": False}}
    ).checkpoint.bundle_prepared


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -0.1])
def test_checkpoint_every_must_be_finite_and_nonnegative(value):
    with pytest.raises(ValueError, match="checkpoint"):
        RunConfig.model_validate({"checkpoint": {"every": value}})


@pytest.mark.parametrize("value", [0, -3])
def test_epochs_must_be_positive(value):
    with pytest.raises(ValidationError):
        RunConfig.model_validate({"train": {"epochs": value}})


def test_train_requires_data(tmp_path: Path) -> None:
    config_path = _write_json(tmp_path / "config.json", {})

    with pytest.raises(ValueError, match="requires a data"):
        load_train_config(config_path)


def test_prepare_requires_prepare(tmp_path: Path) -> None:
    config_path = _write_json(tmp_path / "config.json", {})

    with pytest.raises(ValueError, match="requires a prepare"):
        load_prepare_config(config_path)


@pytest.mark.parametrize(
    "checkpoint",
    [
        {"keep_best": -1},
        {"keep_best": 1},
        {"select_by": "train_loss"},
        {"keep_best": 1, "select_by": "unknown"},
        {"keep_best": 0, "select_by": "train_loss"},
    ],
)
def test_retention_config_rejects_invalid_policy(checkpoint):
    with pytest.raises(ValidationError):
        RunConfig.model_validate({"checkpoint": checkpoint})


def test_retention_and_holdout_config_mapping(tmp_path):
    cfg = RunConfig.model_validate(
        {
            "train": {"holdout_processes": ["Br7"]},
            "checkpoint": {"keep_best": 3, "select_by": "holdout_loss", "every": 10},
        }
    )
    harness = train_harness_config_from_run_config(cfg, run_dir=tmp_path)
    assert harness.holdout_processes == ("Br7",)
    assert harness.checkpoint_keep_best == 3
    assert harness.checkpoint_select_by == "holdout_loss"
    assert (
        RunConfig.model_validate({"checkpoint": {"keep_best": 0}}).checkpoint.select_by
        is None
    )
    path = _write_json(
        tmp_path / "loo.json",
        {"data": {"prepared": "data.json"}, "train": {"holdout_processes": ["Br7"]}},
    )
    with pytest.raises(ValueError, match="train-only"):
        load_loo_config(path)


def test_flow_integral_tolerance_config_mapping_and_roundtrip(tmp_path):
    default = RunConfig()
    assert default.train.flow_integral_relative_tolerance == 1e-2
    assert default.train.flow_integral_volume_fraction == 1e-5
    default_harness = train_harness_config_from_run_config(default, run_dir=tmp_path)
    assert default_harness.flow_integral_relative_tolerance == 1e-2
    assert default_harness.flow_integral_volume_fraction == 1e-5
    cfg = RunConfig.model_validate(
        {
            "train": {
                "flow_integral_relative_tolerance": 2e-4,
                "flow_integral_volume_fraction": 3e-6,
            }
        }
    )
    restored = RunConfig.model_validate_json(cfg.model_dump_json())
    harness = train_harness_config_from_run_config(restored, run_dir=tmp_path)
    assert harness.flow_integral_relative_tolerance == 2e-4
    assert harness.flow_integral_volume_fraction == 3e-6


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
@pytest.mark.parametrize(
    "field", ["flow_integral_relative_tolerance", "flow_integral_volume_fraction"]
)
def test_flow_integral_allowances_must_be_finite_and_positive(field, value):
    with pytest.raises(ValidationError):
        RunConfig.model_validate({"train": {field: value}})


@pytest.mark.parametrize("holdouts", [[], ["Br7", "Br7"]])
def test_train_holdouts_must_be_nonempty_and_unique(holdouts):
    with pytest.raises(ValidationError):
        RunConfig.model_validate({"train": {"holdout_processes": holdouts}})


@pytest.mark.parametrize(
    "config", [{"train": {"devices": "max"}}, {"loo": {"devices_per_fold": 2}}]
)
def test_run_config_rejects_removed_device_keys(config):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RunConfig.model_validate(config)


@pytest.mark.parametrize(
    ("seed", "seeds"), [(3, None), ([3], (3,)), ([5, 0, 2], (5, 0, 2))]
)
def test_a_seed_list_makes_a_sweep(seed, seeds):
    assert run_seeds(RunConfig(train=TrainConfig(seed=seed))) == seeds


@pytest.mark.parametrize("seed", [[], [1, 1], [0, -2], [1.5]])
def test_a_seed_list_must_be_nonempty_unique_and_nonnegative(seed):
    with pytest.raises(ValidationError):
        TrainConfig(seed=seed)


def test_harness_config_refuses_a_seed_sweep(tmp_path: Path):
    with pytest.raises(ValueError, match="seed sweep"):
        train_harness_config_from_run_config(
            RunConfig(train=TrainConfig(seed=[1, 2])), run_dir=tmp_path
        )


def test_a_fresh_config_rejects_a_negative_seed(tmp_path: Path):
    path = _write_json(
        tmp_path / "config.json",
        {"data": {"prepared": "prepared.json"}, "train": {"seed": -1}},
    )
    with pytest.raises(ValueError, match="zero or positive"):
        load_train_config(path)


def test_sweep_members_resolve_custom_config_with_their_own_seed(tmp_path: Path):
    (tmp_path / "custom.py").write_text(
        "def get_custom_config(raw, config):\n"
        "    return {**raw, 'seed': config.train.seed}\n"
    )
    path = _write_json(
        tmp_path / "config.json",
        {
            "data": {"prepared": "prepared.json"},
            "custom_py": "custom.py",
            "custom": {"gain": 2},
            "train": {"seed": [3, 5]},
        },
    )
    loaded = load_train_config(path)

    assert loaded.config.custom == {"gain": 2}  # resolved per member, not here
    member = sweep_member(loaded.config, 5, loaded.custom_module)
    assert member.train.seed == 5
    assert member.custom == {"gain": 2, "seed": 5}


def test_loading_a_sweep_checks_custom_config_for_every_seed(tmp_path: Path):
    (tmp_path / "custom.py").write_text(
        "def get_custom_config(raw, config):\n"
        "    if config.train.seed == 5:\n"
        "        raise TypeError('bad custom for seed 5')\n"
        "    return raw\n"
    )
    path = _write_json(
        tmp_path / "config.json",
        {
            "data": {"prepared": "prepared.json"},
            "custom_py": "custom.py",
            "train": {"seed": [3, 5]},
        },
    )
    with pytest.raises(TypeError, match="seed 5"):
        load_loo_config(path)


def test_sweep_members_get_their_own_raw_custom_section(tmp_path: Path):
    (tmp_path / "custom.py").write_text(
        "def get_custom_config(raw, config):\n"
        "    return {'gain': raw.pop('gain', 1.0)}\n"  # edits raw in place
    )
    path = _write_json(
        tmp_path / "config.json",
        {
            "data": {"prepared": "prepared.json"},
            "custom_py": "custom.py",
            "custom": {"gain": 4.0},
            "train": {"seed": [3, 5]},
        },
    )
    loaded = load_train_config(path)

    for seed in (3, 5):
        member = sweep_member(loaded.config, seed, loaded.custom_module)
        assert member.custom == {"gain": 4.0}
