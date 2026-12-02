"""The `hybrax` command line: `prepare`, `train`, `forward`, `loo`, and `plot`."""

from __future__ import annotations

import argparse
import csv
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from hybrax.format.json_io import load_json
from hybrax.format.serialization import load_process_collection

from .checkpointing import CheckpointWriter, _bundle_prepared_gz
from .forward_plotting import plot_forward_predictions
from .harness import (
    ForwardConfig,
    ForwardResult,
    TrainHarnessResult,
    evaluate_trained_wrapper,
    forward_from_collection,
    prepare_training_for_run,
    print_model_tables,
    train_collection,
    untrained_wrapper_for_run,
    validate_initial_checkpoint,
    with_initial_parameters,
)
from .loo import (
    LOOResult,
    _dispatch_producer,
    _runtime_metadata,
    _validated_runtime_metadata,
    execute_trained_fold,
    prepare_single_fold_from_runtime_artifact,
    produce_runtime_artifact,
    run_loo_cv,
    train_prepared_fold,
)
from .postprocessing import (
    TRAINING_PLOTS,
    aggregate_dense_exports,
    export_predictions_csv,
    read_training_history,
)
from .prepare import prepare_artifact
from .run_config import (
    LoadedRunConfig,
    ModelRef,
    PredictionScope,
    RunConfig,
    load_forward_config,
    load_loo_config,
    load_prepare_config,
    load_train_config,
    resolve_prepared_path,
    run_seeds,
    seed_dir,
    sweep_member,
)
from .runtime_artifact import FORMAT_VERSION
from .runtime_context import original_parent_processes
from .serialization import (
    PreparedInputCache,
    content_hash,
    expand_model_dir,
    file_hash,
    raw_hash,
    read_initial_checkpoint,
    read_json,
    read_run_config_json,
    resolve_custom_py,
    resolve_forward_model_path,
    resolve_run_dir,
    run_config_to_jsonable,
    update_json,
    write_json,
)
from .serialization import (
    environment_versions as _environment_versions,
)
from .sweep import Job, compute_parallel_runs, run_job_pool
from .training_data import TARGET_SOURCE_AUTO
from .utils import load_custom_module


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return number


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hybrax")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ---- prepare ----
    prepare_parser = subparsers.add_parser(
        "prepare",
        help=(
            "Transform a raw hybrax.format process collection into a prepared artifact."
        ),
    )
    prepare_parser.add_argument(
        "--config",
        required=True,
        help="Path to prepare run config JSON.",
    )
    prepare_parser.add_argument(
        "--output-dir",
        default=None,
        help='Override output.dir from the config (default "output"); where '
        "prepare's artifacts are written (prepared.json, prepare_config.json, "
        "optional augmented-data.png, prepare_diagnostics/).",
    )
    prepare_parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Delete everything already in --output-dir, regardless of what put "
            "it there, before writing fresh output."
        ),
    )
    prepare_parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Python logging level.",
    )
    prepare_parser.set_defaults(handler=_handle_prepare)

    # ---- train ----
    train_parser = subparsers.add_parser(
        "train",
        help="Train a hybrid model from a prepared artifact.",
    )
    train_parser.add_argument(
        "--config",
        default=None,
        help=(
            "Path to train run config JSON. A list `train.seed` trains one run per "
            "seed into <output.dir>/seed_<seed>/ (a seed sweep)."
        ),
    )
    train_parser.add_argument(
        "--resume",
        default=None,
        help=(
            "Resume an interrupted seed sweep from its output directory: reload its "
            "bundled train-config.json and rerun every seed whose run did not "
            "complete, from the start. Takes no other options except --log-level."
        ),
    )
    train_parser.add_argument("--seed", type=int, default=None, help=argparse.SUPPRESS)
    train_parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output.dir from the config (the FAIR run directory).",
    )
    train_parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Delete everything already in --output-dir, regardless of what put "
            "it there, before writing fresh output."
        ),
    )
    train_parser.add_argument(
        "--init-from",
        default=None,
        help="Start a new phase from checkpoint weights with fresh optimizer state.",
    )
    train_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Run the full training setup, print the model tables (trainable "
            "structure, reaction schema, scale values) and exit without "
            "training or writing to the output directory."
        ),
    )
    train_parser.add_argument(
        "--epochs",
        type=_positive_int,
        default=None,
        help="Override train.epochs.",
    )
    # Console numeric formatting is config-only (`logging.decimals`), and
    # metrics.csv is always written to the run dir. The old --log-every /
    # --metrics-csv / --metrics-jsonl /
    # --log-process-losses / --log-decimals / --log-header-every flags are gone.
    train_parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Python logging level.",
    )
    train_parser.set_defaults(handler=_handle_train)

    # ---- forward ----
    forward_parser = subparsers.add_parser(
        "forward",
        help=(
            "Load a trained model and run one forward ODE pass per selected "
            "process (no training). Writes configured predictions and a loss table."
        ),
    )
    forward_parser.add_argument(
        "--config",
        required=True,
        help=(
            "forward_config.json: a `models` list of self-contained run/checkpoint "
            "dirs (len 1 = single, >1 = ensemble), plus optional `data` "
            "(prepared / processes) and `output` (dir / predictions / plots)."
        ),
    )
    forward_parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directory forward writes into (overrides output.dir). Defaults to "
            "<first model>/forward."
        ),
    )
    forward_parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Delete everything already in --output-dir, regardless of what put "
            "it there, before writing fresh output."
        ),
    )
    forward_parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Python logging level.",
    )
    forward_parser.set_defaults(handler=_handle_forward)

    # ---- loo ----
    loo_parser = subparsers.add_parser(
        "loo",
        help=(
            "Run leave-one/some-process-out cross-validation from a run config: "
            "resolve folds (loo.per_fold_holdout_sets, or classic leave-one-out "
            "when omitted), train each fold in its own subprocess, and aggregate "
            "holdout losses. The run dir is self-contained (bundled config + "
            "custom.py + prepared); --resume continues an interrupted run."
        ),
    )
    loo_parser.add_argument(
        "--config",
        default=None,
        help=(
            "Path to the run config JSON (same schema as `train` with "
            "`train.holdout_processes` unset, plus an optional `loo` section: "
            "per_fold_holdout_sets). "
            "Required unless --resume."
        ),
    )
    loo_parser.add_argument(
        "--resume",
        default=None,
        help=(
            "Resume an interrupted LOO run from its output directory. Reloads the "
            "bundled loo-config.json verbatim (no overrides) and re-runs only "
            "folds without identity-matched completion records. Mutually "
            "exclusive with --config."
        ),
    )
    loo_parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output.dir from the config (the LOO run directory).",
    )
    loo_parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Delete everything already in --output-dir, regardless of what put "
            "it there, before writing fresh output."
        ),
    )
    internal_loo_mode = loo_parser.add_mutually_exclusive_group()
    internal_loo_mode.add_argument(
        "--produce-runtime", action="store_true", help=argparse.SUPPRESS
    )
    internal_loo_mode.add_argument(
        "--runtime-artifact", default=None, help=argparse.SUPPRESS
    )
    loo_parser.add_argument("--fold", type=int, default=None, help=argparse.SUPPRESS)
    loo_parser.add_argument("--seed", type=int, default=None, help=argparse.SUPPRESS)
    loo_parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Python logging level.",
    )
    loo_parser.set_defaults(handler=_handle_loo)

    # ---- plot ----
    plot_parser = subparsers.add_parser(
        "plot",
        help=(
            "Draw a run's training plots from its metrics.csv. Works while "
            "training is still running."
        ),
    )
    plot_parser.add_argument(
        "run",
        metavar="RUN",
        help=(
            "Run directory, or the path to a metrics.csv. The plots are written "
            "next to metrics.csv."
        ),
    )
    plot_parser.add_argument(
        "--kind",
        action="append",
        choices=list(TRAINING_PLOTS),
        default=None,
        help="Plot to draw; repeat for several. Default: all of them.",
    )
    plot_parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Python logging level.",
    )
    plot_parser.set_defaults(handler=_handle_plot)

    return parser


def _configure_logging(level: str) -> None:
    """Configure CLI logging, with timestamps unless explicitly disabled."""
    timestamps = os.environ.get("HYBRAX_LOG_TIMESTAMPS", "").strip().lower() not in (
        "0",
        "false",
    )
    prefix = "%(asctime)s " if timestamps else ""
    logging.basicConfig(
        level=getattr(logging, level),
        format=f"{prefix}%(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def _handle_prepare(args: argparse.Namespace) -> int:
    _configure_logging(args.log_level)
    loaded = load_prepare_config(args.config)
    cfg = _apply_train_cli_overrides(loaded.config, args)
    output_dir = Path(cfg.output.dir)
    prepared = output_dir / "prepared.json"
    if prepared.exists() and not args.overwrite:
        logging.getLogger(__name__).error(
            "prepared artifact already exists at %s; pass --overwrite to replace it",
            prepared,
        )
        return 1
    if args.overwrite:
        _clear_output_dir_for_overwrite(
            output_dir,
            input_paths=(args.config, cfg.prepare.raw_input, cfg.custom_py),
        )
    prepare_artifact(loaded, output_dir=output_dir)
    return 0


def _select_prediction_processes(
    scope: PredictionScope,
    evaluated_processes: tuple[str, ...],
    parent_processes: tuple[str, ...],
) -> tuple[str, ...]:
    """Select prediction exports while preserving evaluation order."""
    if scope == "none":
        return ()
    if scope == "all":
        return evaluated_processes
    if scope != "parents":
        raise ValueError(f"unknown prediction scope: {scope!r}")
    parents = set(parent_processes)
    return tuple(name for name in evaluated_processes if name in parents)


def _write_train_results(
    *,
    output_dir: Path,
    forward_result: ForwardResult,
    prediction_processes: tuple[str, ...],
) -> None:
    """Write final losses and selected dense predictions."""
    log = logging.getLogger(__name__)
    _table, csv_rows = _format_loss_table(forward_result)
    loss_csv_path = output_dir / "losses.csv"
    _write_loss_csv(csv_rows, loss_csv_path)
    log.info("loss table saved to %s", loss_csv_path)
    predictions_path = output_dir / "predictions.csv"
    if prediction_processes:
        export_predictions_csv(
            forward_result.trained_wrapper,
            forward_result.dense_exports,
            predictions_path,
            process_names=prediction_processes,
        )
    else:
        predictions_path.unlink(missing_ok=True)


def _apply_train_cli_overrides(
    cfg: RunConfig,
    args: argparse.Namespace,
    *,
    resolve_output_symlinks: bool = True,
) -> RunConfig:
    """Apply the few CLI flags that override the config file (CLI wins)."""
    updates: dict[str, Any] = {}
    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
        if resolve_output_symlinks:
            output_dir = output_dir.resolve()
        else:
            output_dir = Path(os.path.abspath(output_dir))
        updates["output"] = cfg.output.model_copy(update={"dir": output_dir})
    if getattr(args, "epochs", None) is not None:
        updates["train"] = cfg.train.model_copy(update={"epochs": int(args.epochs)})
    return cfg.model_copy(update=updates) if updates else cfg


def _check_output_dir_overwrite_safe(
    output_dir: Path,
    *,
    input_paths: tuple[str | Path | None, ...],
    follow_symlinks: bool = True,
) -> None:
    """Reject replacing an output directory that contains a required input."""
    lexical_root = Path(os.path.abspath(output_dir))
    roots = (
        (lexical_root, lexical_root.resolve()) if follow_symlinks else (lexical_root,)
    )
    nested_inputs = []
    for path in input_paths:
        if path is None:
            continue
        input_path = Path(path)
        lexical_input = Path(os.path.abspath(input_path))
        inputs = (
            (lexical_input, lexical_input.resolve())
            if follow_symlinks
            else (lexical_input,)
        )
        if any(
            candidate.is_relative_to(root) for candidate in inputs for root in roots
        ):
            nested_inputs.append(input_path)
    if nested_inputs:
        paths = ", ".join(str(path) for path in nested_inputs)
        raise ValueError(
            f"cannot overwrite output directory {output_dir}: "
            f"it contains input file(s): {paths}"
        )


def _clear_output_dir_for_overwrite(
    output_dir: Path,
    *,
    input_paths: tuple[str | Path | None, ...],
) -> None:
    """Remove an old run without deleting inputs needed by the new run."""
    if output_dir.is_symlink():
        _check_output_dir_overwrite_safe(
            output_dir,
            input_paths=input_paths,
            follow_symlinks=False,
        )
        output_dir.unlink()
        return
    _check_output_dir_overwrite_safe(output_dir, input_paths=input_paths)
    if output_dir.is_file():
        output_dir.unlink()
        return
    if not output_dir.exists():
        return
    for child in output_dir.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def _finalize_run_dir(
    run_dir: Path, result: TrainHarnessResult, config_json: Path
) -> None:
    """Copy the mandatory latest checkpoint to model/, then mark complete."""
    model_dir = run_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    latest = run_dir / "checkpoints" / "latest"
    if not (latest / "params.eqx").is_file():
        raise RuntimeError("training completed without a final checkpoint")
    shutil.copyfile(latest / "params.eqx", model_dir / "params.eqx")
    if (latest / "opt_state.eqx").is_file():
        shutil.copyfile(latest / "opt_state.eqx", model_dir / "opt_state.eqx")
    final_mean = (
        float(result.mean_loss_by_step[-1]) if result.mean_loss_by_step else None
    )
    update_json(
        config_json,
        status="complete",
        finished_at=_now_iso(),
        updates_completed=int(getattr(result, "updates_completed", 0)),
        final_mean_loss=final_mean,
    )


def _handle_train(args: argparse.Namespace) -> int:
    _configure_logging(args.log_level)
    log = logging.getLogger(__name__)

    if args.resume is not None:
        return _resume_train_sweep(args)

    # ---- Fresh run ----
    if args.config is None:
        log.error("train requires --config (or --resume <sweep_dir> to continue)")
        return 1
    loaded = load_train_config(args.config)
    cfg = _apply_train_cli_overrides(loaded.config, args)
    if cfg.data is None:
        raise ValueError("train command requires a data config section")
    if args.seed is not None:
        if args.seed not in (run_seeds(cfg) or ()):
            log.error(
                "--seed is internal to seed sweeps; set the seed in train.seed "
                "(a list of seeds makes a seed sweep)"
            )
            return 1
        cfg = _train_sweep_member(cfg, args.seed, loaded.custom_module)
    elif run_seeds(cfg) is not None and not args.dry_run:
        return _start_train_sweep(args, loaded, cfg)
    if args.dry_run:
        # Before the re-run guard: checking an edited custom.py against a
        # finished run's config is the common case.
        if args.init_from is not None or args.overwrite:
            log.error("--dry-run cannot be combined with --init-from or --overwrite")
            return 1
        if run_seeds(cfg) is not None:
            log.info("seed sweep: showing the model of seed %d", run_seeds(cfg)[0])
        print_model_tables(untrained_wrapper_for_run(cfg, loaded.custom_module))
        return 0
    run_dir = Path(cfg.output.dir)
    config_json = run_dir / "config.json"
    if args.init_from is not None:
        params_path, source_config, source_document = read_initial_checkpoint(
            args.init_from, output_dir=run_dir
        )

    # Re-run guard: block only on a completed run unless --overwrite.
    if config_json.is_file():
        try:
            _, prior = read_run_config_json(config_json)
        except Exception:  # noqa: BLE001 - treat unparsable as overwritable
            prior = {}
        if prior.get("status") == "complete" and not args.overwrite:
            log.error(
                "run dir %s already holds a completed run; pass --overwrite to re-run",
                run_dir,
            )
            return 1

    if not args.overwrite:
        try:
            CheckpointWriter.check_retention_directory(
                run_dir / "checkpoints", keep_best=cfg.checkpoint.keep_best
            )
        except ValueError as exc:
            log.error("%s", exc)
            return 1

    # Hashed before loading; the bundle written below must hold these same bytes,
    # because loading the model trusts the content hash on a raw-hash match.
    prepared_raw_hash = raw_hash(cfg.data.prepared)
    collection = load_process_collection(cfg.data.prepared)
    prepared_hash = content_hash(collection)
    prepared = None
    initial_checkpoint = None
    if args.init_from is not None:
        # Validate and load before --overwrite or any output writes.
        prepared = prepare_training_for_run(collection, cfg, loaded.custom_module)
        validate_initial_checkpoint(
            prepared, source_config, source_document, prepared_hash
        )
        prepared = with_initial_parameters(prepared, params_path)
        state_path = params_path.parent / "train_state.json"
        source_step = (
            read_json(state_path)["step"]
            if state_path.is_file()
            else source_document["updates_completed"]
        )
        initial_checkpoint = {
            "path": str(params_path.parent),
            "step": source_step,
            "params_hash": file_hash(params_path),
            "prepared_hash": prepared_hash,
            "optimizer_state": "fresh",
        }

    if args.overwrite:
        _clear_output_dir_for_overwrite(
            run_dir,
            input_paths=(args.config, cfg.data.prepared, cfg.custom_py),
        )

    # Assemble the FAIR run directory.
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "model").mkdir(exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    bundled_prepared = run_dir / "prepared.json.gz"
    if not (bundled_prepared.exists() and bundled_prepared.samefile(cfg.data.prepared)):
        _bundle_prepared_gz(Path(cfg.data.prepared), bundled_prepared)
    if raw_hash(bundled_prepared) != prepared_raw_hash:
        log.error("train: %s changed while the run started", cfg.data.prepared)
        return 1
    bundled_custom = None
    if cfg.custom_py is not None:
        shutil.copyfile(cfg.custom_py, run_dir / "custom.py")
        bundled_custom = "custom.py"

    document = {
        "status": "running",
        "started_at": _now_iso(),
        "cli_argv": list(sys.argv),
        "config": run_config_to_jsonable(cfg),
        "inputs": {
            "prepared_input": {
                "path": str(cfg.data.prepared),
                "content_hash": prepared_hash,
                "raw_hash": prepared_raw_hash,
            },
            "custom_py": {
                "bundled": bundled_custom,
                "file_hash": (
                    f"sha256:{loaded.custom_py_sha256}"
                    if loaded.custom_py_sha256
                    else None
                ),
            },
            **(
                {"init_checkpoint": initial_checkpoint}
                if initial_checkpoint is not None
                else {}
            ),
        },
        "environment": _environment_versions(),
    }
    write_json(config_json, document)

    try:
        if prepared is None:
            prepared = prepare_training_for_run(collection, cfg, loaded.custom_module)
        del collection
        if cfg.train.holdout_processes is not None and cfg.data.processes is None:
            # Reloading must rebuild static scales/modules from the same split.
            cfg = cfg.model_copy(
                update={
                    "data": cfg.data.model_copy(
                        update={"processes": prepared.config.process_names}
                    )
                }
            )
            update_json(config_json, config=run_config_to_jsonable(cfg))
        result = train_collection(
            prepared.store,
            reaction_module=prepared.reaction_module,
            loss_module=prepared.loss_module,
            config=prepared.config,
            optimizer=prepared.optimizer,
        )
        eval_processes = tuple(
            prepared.config.process_names or prepared.store.process_order
        )
        training_processes = eval_processes
        eval_processes += tuple(prepared.config.holdout_processes or ())
        prediction_processes = _select_prediction_processes(
            cfg.output.predictions,
            eval_processes,
            prepared.prediction_parent_process_names,
        )
        forward_result = evaluate_trained_wrapper(
            result.trained_wrapper,
            prepared.store,
            config=ForwardConfig(
                process_names=eval_processes,
                target_variable_order=prepared.config.target_variable_order,
                target_source=prepared.config.target_source,
                solver_max_steps=prepared.config.solver_max_steps,
                solver_rtol=prepared.config.solver_rtol,
                solver_atol=prepared.config.solver_atol,
                ode_solver=prepared.config.ode_solver,
                solver_use_jump_ts=prepared.config.solver_use_jump_ts,
            ),
            target_names=tuple(prepared.loss_module.loss_names),
            training_process_names=training_processes,
            prediction_process_names=prediction_processes,
        )
        _write_train_results(
            output_dir=run_dir,
            forward_result=forward_result,
            prediction_processes=prediction_processes,
        )
    except Exception as exc:  # record failure, then re-raise
        update_json(
            config_json,
            status="failed",
            error={"type": type(exc).__name__, "message": str(exc)},
            finished_at=_now_iso(),
        )
        raise

    first = result.mean_loss_by_step[0]
    last = result.mean_loss_by_step[-1]
    log.info(
        "training complete: first_mean_loss=%.6g last_mean_loss=%.6g delta=%.6g",
        first,
        last,
        last - first,
    )
    _finalize_run_dir(run_dir, result, config_json)
    log.info("run directory: %s", run_dir)
    return 0


def _train_sweep_member(
    cfg: RunConfig, seed: int, custom_module: Any | None
) -> RunConfig:
    """Return the config of one seed's run in a train seed sweep.

    The output dir is set first, so ``get_custom_config`` sees the config the
    run records and reloads with.
    """
    run_dir = seed_dir(cfg.output.dir, seed)
    cfg = cfg.model_copy(
        update={"output": cfg.output.model_copy(update={"dir": run_dir})}
    )
    return sweep_member(cfg, seed, custom_module)


_SWEEP_INIT_DIR = "init-checkpoint"


def _start_train_sweep(
    args: argparse.Namespace, loaded: LoadedRunConfig, cfg: RunConfig
) -> int:
    """Start a train seed sweep: bundle its inputs, record it, run every seed.

    The sweep directory holds its run record ``config.json``, the bundled
    ``train-config.json`` with copies of ``custom.py``, the prepared data and an
    ``--init-from`` checkpoint (as a LOO run directory bundles its inputs), and
    one ordinary train run per seed in ``seed_<seed>/``. Each seed trains in its
    own ``hybrax train`` subprocess, ``parallel.runs`` at a time, from the
    bundled copies, so later edits to the originals cannot reach any seed.
    """
    log = logging.getLogger(__name__)
    root = Path(cfg.output.dir)
    seeds = run_seeds(cfg)
    # Load the prepared data before --overwrite can delete anything, as a single
    # run does (loading the config already resolved every seed's `custom`).
    collection = load_process_collection(cfg.data.prepared)
    if args.init_from is not None:
        # Every seed's run validates the bundled copy again.
        params_path, source_config, source_document = read_initial_checkpoint(
            args.init_from, output_dir=root
        )
        prepared = prepare_training_for_run(
            collection,
            _train_sweep_member(cfg, seeds[0], loaded.custom_module),
            loaded.custom_module,
        )
        validate_initial_checkpoint(
            prepared, source_config, source_document, content_hash(collection)
        )
        with_initial_parameters(prepared, params_path)
        del prepared
    del collection
    if args.overwrite:
        _clear_output_dir_for_overwrite(
            root, input_paths=(args.config, cfg.data.prepared, cfg.custom_py)
        )
        if root.exists():
            root.rmdir()
    try:
        root.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        log.error(
            "seed sweep output dir %s already exists; pass --overwrite to replace "
            "it or --resume to continue it",
            root,
        )
        return 1

    bundle = _bundle_run_dir(
        raw_config_path=args.config,
        cfg=cfg,
        output_dir=root,
        bundle_name="train-config.json",
        epochs=cfg.train.epochs,
    )
    inputs: dict[str, Any] = {
        "prepared_input": {"path": str(cfg.data.prepared)},
        "custom_py": {
            "bundled": "custom.py" if cfg.custom_py is not None else None,
            "file_hash": (
                f"sha256:{loaded.custom_py_sha256}" if loaded.custom_py_sha256 else None
            ),
        },
    }
    if args.init_from is not None:
        init_dir = root / _SWEEP_INIT_DIR
        init_dir.mkdir()
        shutil.copyfile(params_path, init_dir / "params.eqx")
        write_json(init_dir / "config.json", source_document)
        # A step checkpoint records its step here, not in its config.json.
        if (params_path.parent / "train_state.json").is_file():
            shutil.copyfile(
                params_path.parent / "train_state.json", init_dir / "train_state.json"
            )
        inputs["init_checkpoint"] = {
            "path": str(params_path),
            "params_hash": file_hash(init_dir / "params.eqx"),
            "bundled": _SWEEP_INIT_DIR,
        }
    inputs["bundle_hashes"] = _sweep_bundle_hashes(root)
    write_json(
        root / "config.json",
        {
            "status": "running",
            "started_at": _now_iso(),
            "cli_argv": list(sys.argv),
            "config": run_config_to_jsonable(cfg),
            "inputs": inputs,
            "environment": _environment_versions(),
        },
    )
    return _run_train_sweep(root, bundle, cfg, seeds, args.log_level)


def _sweep_bundle_hashes(root: Path) -> dict[str, str]:
    """Hash every bundled input of a train seed sweep, keyed by relative path."""
    files = ["train-config.json", "prepared.json.gz", "custom.py"]
    files += [
        f"{_SWEEP_INIT_DIR}/{name}"
        for name in ("params.eqx", "config.json", "train_state.json")
    ]
    return {name: file_hash(root / name) for name in files if (root / name).is_file()}


def _resume_train_sweep(args: argparse.Namespace) -> int:
    """Rerun every seed of a train seed sweep whose run did not complete."""
    log = logging.getLogger(__name__)
    if (
        args.config is not None
        or args.output_dir is not None
        or args.epochs is not None
        or args.init_from is not None
        or args.seed is not None
        or args.overwrite
        or args.dry_run
    ):
        log.error("train --resume takes no other options than --log-level")
        return 1
    root = Path(args.resume).resolve()
    bundle = root / "train-config.json"
    config_json = root / "config.json"
    hashes = (
        read_json(config_json).get("inputs", {}).get("bundle_hashes")
        if bundle.is_file() and config_json.is_file()
        else None
    )
    if hashes is None:
        log.error(
            "train --resume: %s is not a seed sweep (it needs a train-config.json "
            "and a config.json with bundled inputs); only seed sweeps can be "
            "resumed",
            root,
        )
        return 1
    # Before loading the bundle, which imports its custom.py and runs hooks.
    if _sweep_bundle_hashes(root) != hashes:
        log.error(
            "train --resume: the bundled inputs in %s changed since the sweep "
            "started; start a fresh sweep instead",
            root,
        )
        return 1
    cfg = load_train_config(bundle).config
    seeds = run_seeds(cfg)
    pending = []
    for seed in seeds:
        run_dir = seed_dir(root, seed)
        run_json = run_dir / "config.json"
        if run_json.is_file() and read_json(run_json).get("status") == "complete":
            continue
        if run_dir.exists():
            shutil.rmtree(run_dir)
        pending.append(seed)
    log.info(
        "train resume: %d/%d seed(s) already complete, running %d remaining",
        len(seeds) - len(pending),
        len(seeds),
        len(pending),
    )
    update_json(config_json, status="running", resumed_at=_now_iso(), error=None)
    return _run_train_sweep(root, bundle, cfg, tuple(pending), args.log_level)


def _run_train_sweep(
    root: Path,
    bundle: Path,
    cfg: RunConfig,
    seeds: tuple[int, ...],
    log_level: str,
) -> int:
    """Train ``seeds`` of a sweep in a job pool and record the outcome."""
    log = logging.getLogger(__name__)
    # Training starts at most one worker per batch process.
    workers = min(cfg.parallel.workers_per_run, cfg.train.batch_size or sys.maxsize)
    n_cpu = os.cpu_count() or 1
    parallel = compute_parallel_runs(len(seeds), n_cpu, cfg.parallel.runs, workers)
    log.info(
        "seed sweep: %d seed run(s), %d cpu(s) -> %d parallel run(s) x %d "
        "worker(s) each",
        len(seeds),
        n_cpu,
        parallel,
        workers,
    )
    jobs = []
    for seed in seeds:
        cmd = [
            sys.executable,
            "-m",
            "hybrax.train.cli",
            "train",
            "--config",
            str(bundle),
            "--seed",
            str(seed),
            "--log-level",
            log_level,
        ]
        if (root / _SWEEP_INIT_DIR).is_dir():
            cmd += ["--init-from", str(root / _SWEEP_INIT_DIR)]
        jobs.append(Job(seed_dir(root, seed).name, cmd))
    config_json = root / "config.json"
    try:
        if jobs:
            run_job_pool(jobs, parallel)
    except Exception as exc:  # record failure, then re-raise
        update_json(
            config_json,
            status="failed",
            error={"type": type(exc).__name__, "message": str(exc)},
            finished_at=_now_iso(),
        )
        raise
    update_json(
        config_json,
        status="complete",
        finished_at=_now_iso(),
        runs=parallel,
        workers_per_run=workers,
    )
    log.info("seed sweep complete: %s", root)
    return 0


def _format_loss_table(result: ForwardResult) -> tuple[str, list[list[str]]]:
    """Render a processes × (total + per-target) loss table.

    Returns ``(printable_string, csv_rows)`` where ``csv_rows[0]`` is the header.
    """
    training_set = set(result.training_process_names)
    headers = ["process", "total", *result.target_names, "split"]
    csv_rows: list[list[str]] = [headers]

    data_rows: list[list[str]] = []
    total_sum = 0.0
    per_target_sum = [0.0] * len(result.target_names)
    train_total_sum = 0.0
    train_per_target_sum = [0.0] * len(result.target_names)
    n_train = 0
    holdout_total_sum = 0.0
    holdout_per_target_sum = [0.0] * len(result.target_names)
    n_holdout = 0
    for name in result.process_names:
        total = result.per_process_total_loss[name]
        per_target = result.per_process_per_target_loss[name]
        split = "train" if name in training_set else "holdout"
        data_rows.append(
            [name, f"{total:.6g}"] + [f"{v:.6g}" for v in per_target] + [split]
        )
        csv_rows.append(
            [name, f"{total:.6g}"] + [f"{v:.6g}" for v in per_target] + [split]
        )
        total_sum += total
        for i, v in enumerate(per_target):
            per_target_sum[i] += v
        if split == "train":
            train_total_sum += total
            n_train += 1
            for i, v in enumerate(per_target):
                train_per_target_sum[i] += v
        else:
            holdout_total_sum += total
            n_holdout += 1
            for i, v in enumerate(per_target):
                holdout_per_target_sum[i] += v

    n = max(len(result.process_names), 1)
    mean_row = (
        ["total (mean)", f"{total_sum / n:.6g}"]
        + [f"{v / n:.6g}" for v in per_target_sum]
        + [""]
    )
    data_rows.append(mean_row)
    csv_rows.append(mean_row)

    if n_train:
        train_mean_row = (
            ["train (mean)", f"{train_total_sum / n_train:.6g}"]
            + [f"{v / n_train:.6g}" for v in train_per_target_sum]
            + ["train"]
        )
        data_rows.append(train_mean_row)
        csv_rows.append(train_mean_row)

    if n_holdout:
        holdout_mean_row = (
            ["holdout (mean)", f"{holdout_total_sum / n_holdout:.6g}"]
            + [f"{v / n_holdout:.6g}" for v in holdout_per_target_sum]
            + ["holdout"]
        )
        data_rows.append(holdout_mean_row)
        csv_rows.append(holdout_mean_row)

    col_widths = [len(h) for h in headers]
    for row in data_rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(cell))

    def _fmt_row(row: list[str]) -> str:
        return " | ".join(cell.ljust(col_widths[i]) for i, cell in enumerate(row))

    # Summary rows: total (mean) + optional train (mean) + optional holdout (mean).
    n_summary = 1 + (1 if n_train else 0) + (1 if n_holdout else 0)
    n_data = len(data_rows) - n_summary

    sep = "-+-".join("-" * w for w in col_widths)
    lines = ["LOSSES (forward evaluation)", _fmt_row(headers), sep]
    for row in data_rows[:n_data]:
        lines.append(_fmt_row(row))
    lines.append(sep)
    for row in data_rows[n_data:]:
        lines.append(_fmt_row(row))
    return "\n".join(lines), csv_rows


def _write_loss_csv(rows: list[list[str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = rows[0]
    data = rows[1:]
    pd.DataFrame(data, columns=headers).to_csv(path, index=False)


def _resolve_model_bundle(
    path: Path,
) -> tuple[Path, Path, RunConfig, Path | None, Path | None]:
    """Resolve a model reference to its config, parameters, data and custom.py."""
    try:
        run_dir, params = resolve_forward_model_path(path)
    except FileNotFoundError as exc:
        raise SystemExit(f"forward: {exc}") from exc
    model_cfg, document = read_run_config_json(run_dir / "config.json")
    custom_py = resolve_custom_py(run_dir, model_cfg, document)
    if (run_dir / "prepared.json.gz").is_file():
        own_prepared: Path | None = run_dir / "prepared.json.gz"
    elif (run_dir / "prepared.json").is_file():
        own_prepared = run_dir / "prepared.json"
    elif model_cfg.data is not None:
        own_prepared = Path(model_cfg.data.prepared)
    else:
        own_prepared = None
    return run_dir, params, model_cfg, own_prepared, custom_py


def _resolve_model_names(models: tuple[ModelRef, ...]) -> list[str]:
    """Return unique, filename-safe names for per-model output directories."""
    raw: list[str] = []
    for ref in models:
        if ref.name:
            raw.append(str(ref.name))
            continue
        run_dir = resolve_run_dir(ref.path)
        nm: str | None = None
        if run_dir is not None:
            try:
                cfg, _ = read_run_config_json(run_dir / "config.json")
                nm = Path(cfg.output.dir).name
            except Exception:  # noqa: BLE001 - fall back to the path basename
                nm = None
        raw.append(nm or Path(ref.path).name)

    assigned: set[str] = set()
    out: list[str] = []
    for name in raw:
        if name in {"", ".", ".."} or "\0" in name or "/" in name or "\\" in name:
            raise ValueError(f"forward model name is not filename-safe: {name!r}")
        candidate = name
        suffix = 2
        while candidate in assigned:
            candidate = f"{name}#{suffix}"
            suffix += 1
        assigned.add(candidate)
        out.append(candidate)
    return out


def _expand_model_refs(models: tuple[ModelRef, ...]) -> tuple[ModelRef, ...]:
    """Replace each LOO run or seed sweep entry by one entry per fold (x seed).

    Expanded members are named ``<entry name or directory name>_<suffix>``; see
    :func:`~hybrax.train.serialization.expand_model_dir`.
    """
    expanded = []
    for ref in models:
        for suffix, path in expand_model_dir(ref.path, ref.checkpoint):
            if suffix is None:
                expanded.append(ModelRef(name=ref.name, path=path))
            else:
                base = ref.name or Path(os.path.abspath(ref.path)).name
                expanded.append(ModelRef(name=f"{base}_{suffix}", path=path))
    return tuple(expanded)


def _handle_forward(args: argparse.Namespace) -> int:
    _configure_logging(args.log_level)
    log = logging.getLogger(__name__)

    # --- Build the forward config (models + data + output all from the file) ---
    fcfg = load_forward_config(args.config)

    try:
        models = _expand_model_refs(fcfg.models)
    except (OSError, ValueError) as exc:
        log.error("forward: %s", exc)
        return 1
    shared_prepared = fcfg.data.prepared if fcfg.data is not None else None
    config_processes = fcfg.data.processes if fcfg.data is not None else None

    if len(models) > 1 and shared_prepared is None:
        log.error(
            "ensemble forward (>1 model) needs a shared `data.prepared`; add a "
            "`data` block with `prepared` so per-model predictions align."
        )
        return 1

    try:
        names = _resolve_model_names(models)
    except ValueError as exc:
        log.error("forward: %s", exc)
        return 1

    bundles: list[tuple[str, Path, Path, Any, Path, str | None]] = []
    for ref, name in zip(models, names, strict=True):
        try:
            run_dir, params_path, model_cfg, own_prepared, custom_path = (
                _resolve_model_bundle(ref.path)
            )
        except ValueError as exc:
            log.error("forward: %s", exc)
            return 1
        run_dir = Path(os.path.abspath(run_dir))
        params_path = Path(os.path.abspath(params_path))
        prepared_value = (
            shared_prepared if shared_prepared is not None else own_prepared
        )
        if prepared_value is None:
            log.error("forward: could not resolve a prepared.json for model %s", name)
            return 1
        prepared = Path(os.path.abspath(resolve_prepared_path(Path(prepared_value))))
        # The custom.py rebuilds the model's reaction module / loss hooks; without
        # it forward_from_collection builds the default module (wrong pytree).
        custom_py = os.path.abspath(custom_path) if custom_path is not None else None
        bundles.append((name, run_dir, params_path, model_cfg, prepared, custom_py))

    # --- Output directory (resolved up-front so the re-run guard fails fast) ---
    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
    elif fcfg.output.dir is not None:
        output_dir = Path(fcfg.output.dir)
    elif fcfg.models[0].checkpoint is not None:
        # A LOO run or seed sweep: write next to its members, not inside the
        # first member's checkpoint directory.
        output_dir = Path(fcfg.models[0].path) / "forward"
    else:
        output_dir = bundles[0][1] / "forward"
    # An ensemble writes no top-level losses.csv, but every forward writes models/.
    existing = (output_dir / "losses.csv").is_file() or (output_dir / "models").is_dir()
    if existing and not args.overwrite:
        log.error(
            "forward results already exist at %s; pass --overwrite to replace them",
            output_dir,
        )
        return 1
    if args.overwrite:
        _clear_output_dir_for_overwrite(
            output_dir,
            input_paths=(
                args.config,
                shared_prepared,
                *(ref.path for ref in models),
                *(bundle[1] / "config.json" for bundle in bundles),
                *(bundle[2] for bundle in bundles),
                *(bundle[4] for bundle in bundles),
                *(bundle[5] for bundle in bundles),
            ),
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Forward each model on its data ---
    per_model: list[tuple[str, ForwardResult]] = []
    prediction_processes: tuple[str, ...] = ()
    plot_collection = None
    # Ensemble members usually share their training and evaluation inputs (e.g.
    # all LOO folds); load, hash and build each shared input only once.
    inputs = PreparedInputCache()
    # One module per distinct custom.py content: LOO folds each record their own
    # copy of the same file, and a fresh import per model would give every model
    # new classes and thus a new JIT cache key, recompiling the evaluation.
    # custom.py is self-contained, so equal content means an equal module.
    custom_modules: dict[str, Any] = {}
    for name, _run_dir, params_path, model_cfg, prepared, custom_py in bundles:
        custom_module = None
        if custom_py is not None:
            source_hash = file_hash(custom_py)
            if source_hash not in custom_modules:
                custom_modules[source_hash] = load_custom_module(custom_py)
            custom_module = custom_modules[source_hash]
        collection = inputs.collection(prepared)
        if plot_collection is None:
            plot_collection = collection
        eval_processes = (
            tuple(config_processes)
            if config_processes
            else tuple(collection.processes.keys())
        )
        unknown_processes = tuple(
            name for name in eval_processes if name not in collection.processes
        )
        if unknown_processes:
            log.error(
                "forward: unknown process names %s; available=%s",
                list(unknown_processes),
                list(collection.processes),
            )
            return 1
        model_targets = model_cfg.data.targets if model_cfg.data is not None else None
        model_source = (
            model_cfg.data.target_source
            if model_cfg.data is not None
            else TARGET_SOURCE_AUTO
        )
        # A run that recorded no data.processes trained on every process of its
        # own prepared input, which forward_from_collection resolves from the run
        # dir and hash-verifies. The CLI must not guess it from the evaluation
        # collection: with a shared prepared input that is a different dataset.
        training_processes = (
            tuple(model_cfg.data.processes)
            if model_cfg.data is not None and model_cfg.data.processes
            else None
        )
        fwd_cfg = ForwardConfig(
            process_names=eval_processes,
            target_variable_order=model_targets,
            target_source=model_source,
            solver_max_steps=int(model_cfg.solver.max_steps),
            solver_rtol=float(model_cfg.solver.rtol),
            solver_atol=float(model_cfg.solver.atol),
            solver_use_jump_ts=bool(model_cfg.solver.jump_ts),
        )
        parent_processes = original_parent_processes(
            tuple(collection.processes),
            tuple(
                getattr(process, "parent_process", None)
                for process in collection.processes.values()
            ),
        )
        prediction_processes = _select_prediction_processes(
            fcfg.output.predictions, eval_processes, parent_processes
        )
        result = forward_from_collection(
            collection,
            model_path=params_path,
            config=fwd_cfg,
            custom_py=custom_py,
            run_config=model_cfg,
            custom_module=custom_module,
            training_process_names=training_processes,
            prediction_process_names=prediction_processes,
            inputs=inputs,
        )
        per_model.append((name, result))

    _write_forward_results(
        output_dir,
        per_model,
        prediction_processes,
        plot_collection,
        plots=fcfg.output.plots,
    )

    return 0


def _write_forward_results(
    output_dir: Path,
    per_model: list[tuple[str, ForwardResult]],
    prediction_processes: tuple[str, ...],
    plot_collection: Any,
    *,
    plots: bool,
) -> None:
    """Write a complete forward result set directly into ``output_dir``."""
    log = logging.getLogger(__name__)
    wrapper0 = per_model[0][1].trained_wrapper

    for name, result in per_model:
        model_dir = output_dir / "models" / name
        model_dir.mkdir(parents=True, exist_ok=True)
        if prediction_processes:
            export_predictions_csv(
                result.trained_wrapper,
                result.dense_exports,
                model_dir / "predictions.csv",
                process_names=prediction_processes,
            )
        _table, model_rows = _format_loss_table(result)
        _write_loss_csv(model_rows, model_dir / "losses.csv")

    if prediction_processes:
        per_model_dense = [result.dense_exports for _name, result in per_model]
        if len(per_model_dense) > 1:
            mean_exports, std_exports = aggregate_dense_exports(per_model_dense)
        else:
            mean_exports, std_exports = per_model_dense[0], None
        export_predictions_csv(
            wrapper0,
            mean_exports,
            output_dir / "predictions.csv",
            process_names=prediction_processes,
        )
        if std_exports is not None:
            export_predictions_csv(
                wrapper0,
                std_exports,
                output_dir / "predictions_std.csv",
                process_names=prediction_processes,
            )
        if plots:
            try:
                plot_forward_predictions(
                    plot_collection,
                    wrapper0,
                    mean_exports,
                    std_exports,
                    _aggregate_forward_plot_losses(
                        [result for _name, result in per_model]
                    ),
                    output_dir,
                )
            except Exception:
                log.exception("failed to create forward prediction plots")

    if len(per_model) > 1:
        # No one loss table describes an ensemble (each member has its own
        # train/holdout split); the members' tables are under models/.
        log.info("ensemble of %d models: losses in models/<name>/", len(per_model))
        return
    table_str, csv_rows = _format_loss_table(per_model[0][1])
    log.info("\n%s", table_str)
    _write_loss_csv(csv_rows, output_dir / "losses.csv")


def _aggregate_forward_plot_losses(
    results: list[ForwardResult],
) -> dict[str, tuple[float, dict[str, float]]]:
    """Average named and total losses across ensemble members by process."""
    loss_names = results[0].target_names
    losses_by_result = [
        {
            process_name: dict(
                zip(
                    result.target_names,
                    result.per_process_per_target_loss[process_name],
                    strict=True,
                )
            )
            for process_name in result.process_names
        }
        for result in results
    ]
    if any(set(result.target_names) != set(loss_names) for result in results[1:]):
        raise ValueError("ensemble members have different named losses")

    losses: dict[str, tuple[float, dict[str, float]]] = {}
    for process_name in results[0].process_names:
        total_loss = sum(
            result.per_process_total_loss[process_name] for result in results
        ) / len(results)
        named_losses = {
            loss_name: sum(
                result_losses[process_name][loss_name]
                for result_losses in losses_by_result
            )
            / len(results)
            for loss_name in loss_names
        }
        losses[process_name] = total_loss, named_losses
    return losses


def _handle_loo(args: argparse.Namespace) -> int:
    _configure_logging(args.log_level)
    log = logging.getLogger(__name__)

    if args.produce_runtime or args.runtime_artifact is not None:
        if args.resume is not None or args.config is None:
            log.error("internal LOO modes require --config and cannot resume")
            return 1
        loaded = load_loo_config(args.config)
        cfg = _apply_train_cli_overrides(
            loaded.config, args, resolve_output_symlinks=False
        )
        if cfg.data is None:
            raise ValueError("LOO command requires a data config section")
        output_dir = Path(cfg.output.dir)
        if args.produce_runtime:
            if args.fold is not None or args.seed is not None:
                log.error("--produce-runtime cannot select a fold or seed")
                return 1
            produce_runtime_artifact(
                cfg=cfg,
                custom_module=loaded.custom_module,
                output_dir=output_dir,
                bundle_path=Path(args.config),
            )
            return 0
        if args.fold is None:
            log.error("--runtime-artifact requires --fold")
            return 1
        prepared_fold = prepare_single_fold_from_runtime_artifact(
            cfg=cfg,
            custom_module=loaded.custom_module,
            output_dir=output_dir,
            bundle_path=Path(args.config),
            artifact_path=Path(args.runtime_artifact),
            fold_idx=args.fold,
            seed=args.seed,
        )
        trained_fold = train_prepared_fold(prepared_fold)
        del prepared_fold
        execute_trained_fold(trained_fold)
        return 0

    # ---- resume: reload only the self-contained bundle and runtime state ----
    if args.resume is not None:
        if args.config is not None:
            log.error("loo: --resume and --config are mutually exclusive")
            return 1
        resume_dir = Path(args.resume).resolve()
        bundle = resume_dir / "loo-config.json"
        if not bundle.is_file():
            log.error(
                "loo --resume: %s has no loo-config.json (not a LOO run dir)",
                resume_dir,
            )
            return 1
        config_json = resume_dir / "config.json"
        if not config_json.is_file():
            log.error(
                "loo --resume: %s has no config.json; initialization did not "
                "complete, use --overwrite to replace it",
                resume_dir,
            )
            return 1
        loaded = load_loo_config(bundle)
        cfg = loaded.config
        if cfg.data is None:
            raise ValueError("LOO run dir config is missing a data section")
        # Validate before the first status write so a rejected resume leaves the
        # run record untouched; run_loo_cv revalidates from the same manifest.
        _runtime_metadata(resume_dir, bundle_path=bundle, custom_path=cfg.custom_py)
        update_json(config_json, status="running", resumed_at=_now_iso())
        try:
            result = run_loo_cv(
                cfg=cfg,
                config_path=bundle,
                output_dir=resume_dir,
                resume=True,
            )
        except Exception as exc:  # record failure, then re-raise
            update_json(
                config_json,
                status="failed",
                error={"type": type(exc).__name__, "message": str(exc)},
                finished_at=_now_iso(),
            )
            raise
        update_json(config_json, **_loo_completion(result))
        log.info("LOO resume complete: %s", _loo_summary_line(result))
        return 0

    if args.config is None:
        log.error("loo requires --config (or --resume <run_dir> to continue)")
        return 1

    loaded = load_loo_config(args.config)
    cfg = _apply_train_cli_overrides(loaded.config, args, resolve_output_symlinks=False)
    if cfg.data is None:
        raise ValueError("loo command requires a data config section")
    output_dir = Path(cfg.output.dir)

    config_json = output_dir / "config.json"
    if args.overwrite:
        _clear_output_dir_for_overwrite(
            output_dir,
            input_paths=(args.config, cfg.data.prepared, cfg.custom_py),
        )
        if output_dir.exists():
            output_dir.rmdir()
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        log.error(
            "LOO output dir %s already exists; pass --overwrite to replace it "
            "or --resume to continue it",
            output_dir,
        )
        return 1

    bundle_path = _bundle_run_dir(
        raw_config_path=args.config, cfg=cfg, output_dir=output_dir
    )
    # Reload the bundle so every child and the parent use the same relative,
    # movable config identity. This path deliberately does not deserialize data.
    bundled = load_loo_config(bundle_path)
    bundled_cfg = bundled.config
    document = {
        "status": "running",
        "started_at": _now_iso(),
        "cli_argv": list(sys.argv),
        "config": run_config_to_jsonable(cfg),
        "inputs": {
            "prepared_input": {"path": str(cfg.data.prepared)},
            "custom_py": {
                "bundled": "custom.py" if cfg.custom_py is not None else None,
                "file_hash": (
                    f"sha256:{loaded.custom_py_sha256}"
                    if loaded.custom_py_sha256
                    else None
                ),
            },
        },
        "environment": _environment_versions(),
    }
    try:
        producer_rc = _dispatch_producer(bundle_path, output_dir)
        if producer_rc != 0:
            raise RuntimeError(f"LOO runtime producer failed: exit {producer_rc}")
        metadata = _validated_runtime_metadata(
            output_dir / "runtime-artifact",
            bundle_path=bundle_path,
            custom_path=bundled_cfg.custom_py,
        )
        document["runtime_artifact"] = {
            "format_version": FORMAT_VERSION,
            "identity": metadata.identity,
        }
        write_json(config_json, document)
    except Exception:
        if not config_json.exists():
            shutil.rmtree(output_dir / "runtime-artifact", ignore_errors=True)
        raise

    try:
        result = run_loo_cv(
            cfg=bundled_cfg,
            config_path=bundle_path,
            output_dir=output_dir,
        )
    except Exception as exc:  # record failure, then re-raise
        update_json(
            config_json,
            status="failed",
            error={"type": type(exc).__name__, "message": str(exc)},
            finished_at=_now_iso(),
        )
        raise

    update_json(config_json, **_loo_completion(result))
    log.info(
        "LOO complete: %s (%d parallel x %d worker(s) each)",
        _loo_summary_line(result),
        result.runs,
        result.workers_per_run,
    )
    return 0


def _loo_completion(result: LOOResult) -> dict[str, Any]:
    """Fields a finished LOO run adds to its ``config.json`` record.

    A plain run records its aggregate; a seed sweep records each seed's aggregate
    under its ``seed_<seed>`` directory name.
    """
    fields: dict[str, Any] = {
        "status": "complete",
        "finished_at": _now_iso(),
        "n_folds": result.n_folds,
        "runs": result.runs,
        "workers_per_run": result.workers_per_run,
    }
    if result.seeds is None:
        fields["aggregate"] = result.aggregates[0]
    else:
        fields["aggregates"] = {
            run_dir.name: aggregate
            for run_dir, aggregate in zip(
                result.run_dirs, result.aggregates, strict=True
            )
        }
    return fields


def _loo_summary_line(result: LOOResult) -> str:
    if result.seeds is None:
        return f"{result.n_folds} fold(s); aggregate={result.aggregates[0]}"
    return (
        f"{len(result.seeds)} seed(s) x {result.n_folds} fold(s); per-seed "
        "aggregates in seed_<seed>/loo_aggregate.json"
    )


def _handle_plot(args: argparse.Namespace) -> int:
    _configure_logging(args.log_level)
    run = Path(args.run)
    metrics_csv = run / "metrics.csv" if run.is_dir() else run
    try:
        history = read_training_history(metrics_csv)
    except (OSError, ValueError, csv.Error) as exc:
        logging.getLogger(__name__).error("plot: %s", exc)
        return 1
    for kind in dict.fromkeys(args.kind or TRAINING_PLOTS):
        TRAINING_PLOTS[kind](history, metrics_csv.parent)
    return 0


def _bundle_run_dir(
    *,
    raw_config_path: str,
    cfg: RunConfig,
    output_dir: Path,
    bundle_name: str = "loo-config.json",
    epochs: int | None = None,
) -> Path:
    """Materialise a self-contained LOO run or seed sweep dir.

    Copies ``custom.py`` and compressed prepared data into ``output_dir`` and
    writes a loadable ``bundle_name`` whose ``custom_py``, ``data.prepared``
    and ``output.dir`` are RELATIVE to the run dir (so it stays valid even if the
    whole dir is moved). Folds inherit ``data.prepared``, so their checkpoints
    copy this file instead of compressing it again. Every job of the run reads
    these copies, so editing the original inputs mid-run or before ``--resume``
    cannot change what later jobs train on. ``epochs`` (``--epochs``) overrides
    ``train.epochs``. Returns the bundled config path.
    """
    assert cfg.data is not None
    prepared_name = "prepared.json.gz"
    _bundle_prepared_gz(Path(cfg.data.prepared), output_dir / prepared_name)

    custom_name: str | None = None
    if cfg.custom_py is not None:
        shutil.copyfile(cfg.custom_py, output_dir / "custom.py")
        custom_name = "custom.py"

    raw = load_json(raw_config_path)
    raw.setdefault("data", {})["prepared"] = prepared_name
    if custom_name is not None:
        raw["custom_py"] = custom_name
    else:
        raw.pop("custom_py", None)
    raw.setdefault("output", {})["dir"] = "."
    if epochs is not None:
        raw.setdefault("train", {})["epochs"] = epochs

    bundle_path = output_dir / bundle_name
    write_json(bundle_path, raw)
    return bundle_path


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch to the selected subcommand's handler.

    Args:
        argv: Argument list to parse, or ``None`` to parse ``sys.argv``.

    Returns:
        The process exit code returned by the dispatched handler.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    handler = args.handler
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
