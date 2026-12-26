"""
Tests for hybrax.format data structures (current architecture).
"""

import logging

import jax.numpy as jnp
import pytest

from hybrax.format import (
    AugmentedBioProcess,
    BioProcess,
    BioProcessCollection,
    BioProcessMetadata,
    FeedMedium,
    FeedMediumComponent,
    Inflow,
    ProcessVariable,
    ReactionOde,
    ReactorMedium,
    ReactorMediumComponent,
    StaticVariable,
    TimeAxis,
    TimeSeries,
    Volume,
    dataclasses,
    silence_assumptions,
)
from hybrax.format.dataclasses import _format_reaction_ode_lines
from hybrax.format.mechanistic import get_process_ordering
from hybrax.format.serialization import (
    load_process_collection,
    save_process_collection,
)

# ---------------------------------------------------------------------------
# Low-level structures
# ---------------------------------------------------------------------------


def test_time_axis_creation():
    ta = TimeAxis(unit="hours", start=0.0, end=48.0, time_reference="inoculation")
    assert ta.unit == "hours"
    assert ta.start == 0.0
    assert ta.end == 48.0
    assert ta.time_reference == "inoculation"


def test_timeseries_creation():
    ts = TimeSeries(
        times=jnp.array([0.0, 12.0, 24.0, 36.0, 48.0]),
        values=jnp.array([0.1, 1.2, 3.5, 5.8, 6.0]),
    )
    assert ts.times.shape == (5,)
    assert ts.values.shape == (5,)


def test_static_variable_creation():
    sv = StaticVariable(value=0.5)
    assert sv.value == 0.5


def test_bioprocess_metadata_creation():
    meta = BioProcessMetadata(name="batch_001", process_type="batch")
    assert meta.name == "batch_001"
    assert meta.process_type == "batch"
    assert meta.notes is None


def test_bioprocess_metadata_with_notes():
    meta = BioProcessMetadata(
        name="fb_001", process_type="fed_batch", notes="Replicate A"
    )
    assert meta.notes == "Replicate A"


# ---------------------------------------------------------------------------
# Component structures
# ---------------------------------------------------------------------------


def test_process_variable_timeseries():
    ts = TimeSeries(
        times=jnp.array([0.0, 1.0, 2.0]),
        values=jnp.array([37.0, 37.0, 37.0]),
    )
    pv = ProcessVariable(name="temperature", unit="°C", is_controlled=True, values=ts)
    assert pv.name == "temperature"
    assert pv.is_controlled is True
    assert hasattr(pv.values, "times")


def test_process_variable_static():
    sv = StaticVariable(value=7.0)
    pv = ProcessVariable(name="pH", unit="", is_controlled=False, values=sv)
    assert pv.name == "pH"
    assert isinstance(pv.values, StaticVariable)


def test_feed_medium_component_static():
    fmc = FeedMediumComponent(
        name="glucose",
        unit="g/L",
        concentration=StaticVariable(value=500.0),
    )
    assert fmc.name == "glucose"
    assert fmc.concentration.value == 500.0


def test_feed_medium_component_timeseries():
    ts = TimeSeries(times=jnp.array([0.0, 1.0]), values=jnp.array([100.0, 200.0]))
    fmc = FeedMediumComponent(name="glucose", unit="g/L", concentration=ts)
    assert hasattr(fmc.concentration, "times")


def test_reactor_medium_component_timeseries():
    ts = TimeSeries(times=jnp.array([0.0, 1.0, 2.0]), values=jnp.array([0.1, 0.5, 1.0]))
    rc = ReactorMediumComponent(name="biomass", unit="g/L", concentration=ts)
    assert rc.name == "biomass"
    assert rc.bounds == (0.0, None)


def test_reactor_medium_component_static():
    rc = ReactorMediumComponent(
        name="biomass",
        unit="g/L",
        concentration=StaticVariable(value=1.0),
    )
    assert isinstance(rc.concentration, StaticVariable)


@pytest.mark.parametrize(
    "component_class", [FeedMediumComponent, ReactorMediumComponent]
)
def test_medium_component_rejects_scalar_concentration(component_class):
    with pytest.raises(TypeError, match="concentration must be a TimeSeries"):
        component_class(
            name="glucose",
            unit="g/L",
            concentration=1.0,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Medium-level structures
# ---------------------------------------------------------------------------


def test_feed_medium_empty_components():
    fm = FeedMedium(name="glucose_feed", density=1.0, density_unit="kg/L")
    assert fm.name == "glucose_feed"
    assert fm.components == {}


def test_feed_medium_with_components():
    fmc = FeedMediumComponent(
        name="glucose",
        unit="g/L",
        concentration=StaticVariable(value=500.0),
    )
    fm = FeedMedium(
        name="glucose_feed",
        density=1.1,
        density_unit="kg/L",
        components={"glucose": fmc},
    )
    assert "glucose" in fm.components
    assert fm.density == 1.1


def test_reactor_medium_empty_components():
    rm = ReactorMedium(name="medium", density=1.0, density_unit="kg/L")
    assert rm.components == {}


def test_reactor_medium_with_components():
    ts = TimeSeries(times=jnp.array([0.0, 1.0]), values=jnp.array([0.1, 0.5]))
    rc = ReactorMediumComponent(name="biomass", unit="g/L", concentration=ts)
    rm = ReactorMedium(
        name="medium", density=1.0, density_unit="kg/L", components={"biomass": rc}
    )
    assert "biomass" in rm.components


def test_volume_change_continuous():
    ts = TimeSeries(
        times=jnp.array([0.0, 5.0, 10.0]), values=jnp.array([0.0, 0.5, 1.0])
    )
    fm = FeedMedium(name="f", density=1.0, density_unit="kg/L")
    vc = Inflow(
        name="feed",
        unit="L",
        is_controlled=True,
        is_continuous=True,
        feed_medium=fm,
        values=ts,
    )
    assert vc.name == "feed"
    assert vc.is_continuous is True
    assert vc.values.times.shape == (3,)


def test_volume_change_discrete():
    ts = TimeSeries(times=jnp.array([2.0, 5.0]), values=jnp.array([0.5, 0.5]))
    fm = FeedMedium(name="f", density=1.0, density_unit="kg/L")
    vc = Inflow(
        name="bolus",
        unit="L",
        is_controlled=True,
        is_continuous=False,
        feed_medium=fm,
        values=ts,
    )
    assert vc.is_continuous is False


def test_volume_default_volume_changes():
    vol = Volume(initial_volume=1.0, unit="L")
    assert vol.initial_volume == 1.0
    assert vol.volume_changes == {}


def test_volume_with_changes():
    ts = TimeSeries(times=jnp.array([0.0, 10.0]), values=jnp.array([0.0, 0.5]))
    fm = FeedMedium(name="f", density=1.0, density_unit="kg/L")
    vc = Inflow(
        name="feed",
        unit="L",
        is_controlled=True,
        is_continuous=True,
        feed_medium=fm,
        values=ts,
    )
    vol = Volume(initial_volume=1.0, unit="L", volume_changes={"feed": vc})
    assert "feed" in vol.volume_changes


# ---------------------------------------------------------------------------
# Process-level structures
# ---------------------------------------------------------------------------


def test_bioprocess_requires_volume():
    with pytest.raises(ValueError, match="BioProcess.volume is required"):
        BioProcess(
            metadata=BioProcessMetadata(name="batch_001", process_type="batch"),
            time_axis=TimeAxis(
                unit="hours", start=0.0, end=24.0, time_reference="inoculation"
            ),
            volume=None,  # type: ignore[arg-type]
            reactor_medium=ReactorMedium(
                name="medium", density=1.0, density_unit="kg/L"
            ),
        )


def test_bioprocess_requires_reactor_medium():
    with pytest.raises(ValueError, match="BioProcess.reactor_medium is required"):
        BioProcess(
            metadata=BioProcessMetadata(name="batch_001", process_type="batch"),
            time_axis=TimeAxis(
                unit="hours", start=0.0, end=24.0, time_reference="inoculation"
            ),
            volume=Volume(initial_volume=1.0, unit="L"),
            reactor_medium=None,  # type: ignore[arg-type]
        )


def test_bioprocess_requires_time_axis():
    with pytest.raises(ValueError, match="BioProcess.time_axis is required"):
        BioProcess(
            metadata=BioProcessMetadata(name="batch_001", process_type="batch"),
            time_axis=None,  # type: ignore[arg-type]
            volume=Volume(initial_volume=1.0, unit="L"),
            reactor_medium=ReactorMedium(
                name="medium", density=1.0, density_unit="kg/L"
            ),
        )


def test_bioprocess_minimal():
    process = BioProcess(
        metadata=BioProcessMetadata(name="batch_001", process_type="batch"),
        time_axis=TimeAxis(
            unit="hours", start=0.0, end=24.0, time_reference="inoculation"
        ),
        volume=Volume(initial_volume=1.0, unit="L"),
        reactor_medium=ReactorMedium(name="medium", density=1.0, density_unit="kg/L"),
    )
    assert process.metadata.name == "batch_001"
    assert process.metadata.process_type == "batch"
    assert process.process_variables == {}


def test_bioprocess_autogen_reaction_ode_requires_biomass():
    """When ``reaction_ode`` is omitted and the reactor medium has
    components, ``__post_init__`` auto-generates a default block — and
    that auto-generation requires a 'biomass' reactor component."""
    rm = ReactorMedium(
        name="medium",
        density=1.0,
        density_unit="kg/L",
        components={
            "glucose": ReactorMediumComponent(
                name="glucose",
                unit="g/L",
                concentration=TimeSeries(
                    times=jnp.array([0.0, 1.0]),
                    values=jnp.array([10.0, 5.0]),
                ),
            ),
        },
    )
    with pytest.raises(ValueError, match="biomass"):
        BioProcess(
            metadata=BioProcessMetadata(name="p", process_type="batch"),
            time_axis=TimeAxis(
                unit="hours", start=0.0, end=2.0, time_reference="inoculation"
            ),
            volume=Volume(initial_volume=1.0, unit="L"),
            reactor_medium=rm,
        )


def test_bioprocess_user_defined_reaction_ode_skips_biomass_check():
    """When the user supplies their own ``reaction_ode``,
    ``__post_init__`` skips auto-generation and the biomass-component
    requirement does not apply — the user's block is the source of truth."""
    rm = ReactorMedium(
        name="medium",
        density=1.0,
        density_unit="kg/L",
        components={
            "glucose": ReactorMediumComponent(
                name="glucose",
                unit="g/L",
                concentration=TimeSeries(
                    times=jnp.array([0.0, 1.0]),
                    values=jnp.array([10.0, 5.0]),
                ),
            ),
        },
    )
    user_block = ReactionOde(
        rates={"q_glucose": (None, None)},
        derivatives={"glucose": "q_glucose"},
    )
    process = BioProcess(
        metadata=BioProcessMetadata(name="p", process_type="batch"),
        time_axis=TimeAxis(
            unit="hours", start=0.0, end=2.0, time_reference="inoculation"
        ),
        volume=Volume(initial_volume=1.0, unit="L"),
        reactor_medium=rm,
        reaction_ode=user_block,
    )
    assert process.reaction_ode is user_block


# ---------------------------------------------------------------------------
# Smart defaults: assumption notices, silencing, Inflow-concentration fill
# ---------------------------------------------------------------------------


def _process_with_incomplete_feed(silence=False):
    rm = ReactorMedium(
        name="medium",
        components={
            "biomass": ReactorMediumComponent(
                name="biomass",
                unit="g/L",
                concentration=TimeSeries(
                    times=jnp.array([0.0, 1.0]), values=jnp.array([1.0, 2.0])
                ),
            ),
            "product": ReactorMediumComponent(
                name="product",
                unit="g/L",
                concentration=TimeSeries(
                    times=jnp.array([0.0, 1.0]), values=jnp.array([0.0, 1.0])
                ),
            ),
        },
    )
    fm = FeedMedium(
        name="glucose_feed",
        components={
            "glucose": FeedMediumComponent(
                name="glucose", unit="g/L", concentration=StaticVariable(400.0)
            )
        },
    )
    vc = Inflow(
        name="feed",
        unit="L",
        is_controlled=True,
        is_continuous=True,
        feed_medium=fm,
        values=TimeSeries(times=jnp.array([0.0, 1.0]), values=jnp.array([0.0, 0.1])),
    )
    kwargs = {
        "metadata": BioProcessMetadata(name="p", process_type="fed_batch"),
        "time_axis": TimeAxis(unit="hours", start=0.0, end=1.0, time_reference="x"),
        "volume": Volume(initial_volume=1.0, unit="L", volume_changes={"feed": vc}),
        "reactor_medium": rm,
    }
    if silence:
        with silence_assumptions():
            process = BioProcess(**kwargs)
    else:
        process = BioProcess(**kwargs)
    return process, fm


def test_missing_inflow_concentrations_remain_sparse_and_are_announced(caplog):
    with caplog.at_level(logging.INFO, logger="hybrax.format"):
        _process, fm = _process_with_incomplete_feed()
    assert set(fm.components) == {"glucose"}
    messages = [r.message for r in caplog.records]
    assert any("Assumption:" in m for m in messages)
    assert any("biomass" in m and "product" in m for m in messages)


def test_caller_owned_inflow_can_be_reused_across_reactor_schemas():
    feed_components = {
        "biomass": FeedMediumComponent(
            name="biomass", unit="g/L", concentration=StaticVariable(0.0)
        )
    }
    feed = FeedMedium(name="feed", components=feed_components)
    inflow = Inflow(
        name="feed",
        unit="L",
        is_controlled=True,
        is_continuous=True,
        feed_medium=feed,
        values=TimeSeries(times=jnp.array([0.0, 1.0]), values=jnp.array([0.0, 0.1])),
    )

    def make_process(component_names):
        return BioProcess(
            metadata=BioProcessMetadata(name="p", process_type="fed_batch"),
            time_axis=TimeAxis(unit="hours", start=0.0, end=1.0, time_reference="x"),
            volume=Volume(
                initial_volume=1.0, unit="L", volume_changes={"feed": inflow}
            ),
            reactor_medium=ReactorMedium(
                name="medium",
                components={
                    name: ReactorMediumComponent(
                        name=name,
                        unit="g/L",
                        concentration=TimeSeries(
                            times=jnp.array([0.0, 1.0]),
                            values=jnp.array([1.0, 2.0]),
                        ),
                    )
                    for name in component_names
                },
            ),
        )

    process_a = make_process(("biomass", "glucose"))
    process_b = make_process(("biomass",))

    assert feed.components is feed_components
    assert set(feed_components) == {"biomass"}
    assert get_process_ordering(process_a).name_modeled_RMCs == ("biomass", "glucose")
    assert get_process_ordering(process_b).name_modeled_RMCs == ("biomass",)


def test_fully_specified_feed_produces_no_assumption_print(caplog):
    rm = ReactorMedium(
        name="medium",
        components={
            "biomass": ReactorMediumComponent(
                name="biomass",
                unit="g/L",
                concentration=TimeSeries(
                    times=jnp.array([0.0, 1.0]), values=jnp.array([1.0, 2.0])
                ),
            ),
        },
    )
    fm = FeedMedium(
        name="glucose_feed",
        components={
            "biomass": FeedMediumComponent(
                name="biomass", unit="g/L", concentration=StaticVariable(0.0)
            )
        },
    )
    vc = Inflow(
        name="feed",
        unit="L",
        is_controlled=True,
        is_continuous=True,
        feed_medium=fm,
        values=TimeSeries(times=jnp.array([0.0, 1.0]), values=jnp.array([0.0, 0.1])),
    )
    with caplog.at_level(logging.INFO, logger="hybrax.format"):
        BioProcess(
            metadata=BioProcessMetadata(name="p", process_type="fed_batch"),
            time_axis=TimeAxis(unit="hours", start=0.0, end=1.0, time_reference="x"),
            volume=Volume(initial_volume=1.0, unit="L", volume_changes={"feed": vc}),
            reactor_medium=rm,
        )
    messages = [r.message.lower() for r in caplog.records]
    assert not any("feed medium" in m and "did not define" in m for m in messages)


def test_missing_feed_medium_entirely_is_not_filled():
    """feed_medium=None stays untouched; no medium identity can be inferred."""
    rm = ReactorMedium(
        name="medium",
        components={
            "biomass": ReactorMediumComponent(
                name="biomass",
                unit="g/L",
                concentration=TimeSeries(
                    times=jnp.array([0.0, 1.0]), values=jnp.array([1.0, 2.0])
                ),
            ),
        },
    )
    vc = Inflow(
        name="feed",
        unit="L",
        is_controlled=True,
        is_continuous=True,
        feed_medium=None,
        values=TimeSeries(times=jnp.array([0.0, 1.0]), values=jnp.array([0.0, 0.1])),
    )
    process = BioProcess(
        metadata=BioProcessMetadata(name="p", process_type="fed_batch"),
        time_axis=TimeAxis(unit="hours", start=0.0, end=1.0, time_reference="x"),
        volume=Volume(initial_volume=1.0, unit="L", volume_changes={"feed": vc}),
        reactor_medium=rm,
    )
    assert process.volume.volume_changes["feed"].feed_medium is None


def test_silence_assumptions_suppresses_inflow_notice(caplog):
    with caplog.at_level(logging.INFO, logger="hybrax.format"):
        _process, fm = _process_with_incomplete_feed(silence=True)
    assert set(fm.components) == {"glucose"}
    assert [r for r in caplog.records if r.name.startswith("hybrax.format")] == []


def test_silence_assumptions_suppresses_reaction_ode_notice(caplog):
    rm = ReactorMedium(
        name="medium",
        components={
            "biomass": ReactorMediumComponent(
                name="biomass",
                unit="g/L",
                concentration=TimeSeries(
                    times=jnp.array([0.0, 1.0]), values=jnp.array([1.0, 2.0])
                ),
            ),
        },
    )
    with (
        caplog.at_level(logging.INFO, logger="hybrax.format"),
        silence_assumptions(),
    ):
        BioProcess(
            metadata=BioProcessMetadata(name="p", process_type="batch"),
            time_axis=TimeAxis(
                unit="hours", start=0.0, end=1.0, time_reference="inoculation"
            ),
            volume=Volume(initial_volume=1.0, unit="L"),
            reactor_medium=rm,
        )
    assert [r for r in caplog.records if r.name.startswith("hybrax.format")] == []


def test_silence_assumptions_restores_state_after_exception():
    with pytest.raises(RuntimeError), silence_assumptions():
        raise RuntimeError("boom")
    assert dataclasses._ANNOUNCE_ASSUMPTIONS is True


def test_density_defaults_are_silent(caplog):
    """density/density_unit default to 1.0/kg/L without any log record —
    unlike omitted Inflow concentrations, this default never affects
    computed results (mechanistic.py never reads it), so there's nothing
    for a notice to usefully warn about."""
    with caplog.at_level(logging.INFO, logger="hybrax.format"):
        fm = FeedMedium(name="f")
        rm = ReactorMedium(name="medium")
    assert fm.density == 1.0
    assert fm.density_unit == "kg/L"
    assert rm.density == 1.0
    assert rm.density_unit == "kg/L"
    assert [r for r in caplog.records if r.name.startswith("hybrax.format")] == []


def test_format_reaction_ode_lines_direct():
    bo = ReactionOde(
        rates={"q_biomass": (None, None)},
        derivatives={"biomass": "q_biomass * biomass"},
    )
    lines = _format_reaction_ode_lines(bo, prefix="  ")
    joined = "\n".join(lines)
    assert "Rates (1):" in joined
    assert "q_biomass" in joined
    assert "Derivatives (1):" in joined
    assert "q_biomass * biomass" in joined


def test_bioprocess_with_process_variables():
    ts = TimeSeries(times=jnp.array([0.0, 1.0]), values=jnp.array([37.0, 37.0]))
    pv = ProcessVariable(name="temperature", unit="°C", is_controlled=True, values=ts)
    process = BioProcess(
        metadata=BioProcessMetadata(name="p1", process_type="batch"),
        time_axis=TimeAxis(
            unit="hours", start=0.0, end=10.0, time_reference="inoculation"
        ),
        volume=Volume(initial_volume=1.0, unit="L"),
        reactor_medium=ReactorMedium(name="medium", density=1.0, density_unit="kg/L"),
        process_variables={"temperature": pv},
    )
    assert "temperature" in process.process_variables


def test_process_variable_constant_is_a_controlled_static_variable():
    g0 = ProcessVariable.constant("g0", 2.5, "-")

    assert g0 == ProcessVariable(
        name="g0", unit="-", is_controlled=True, values=StaticVariable(2.5)
    )


def test_constants_list_only_controlled_static_process_variables():
    process = _make_minimal_process()
    process.process_variables = {
        "temperature": ProcessVariable(
            name="temperature",
            unit="degC",
            is_controlled=True,
            values=TimeSeries(
                times=jnp.array([0.0, 1.0]), values=jnp.array([37.0, 37.0])
            ),
        ),
        "g0": ProcessVariable.constant("g0", 2.5, "-"),
        "stirrer": ProcessVariable.constant("stirrer", 400.0, "rpm"),
        # A static *modeled* variable is not a constant (and is rejected when
        # the process ordering is built).
        "ph": ProcessVariable(
            name="ph", unit="-", is_controlled=False, values=StaticVariable(7.0)
        ),
    }

    assert list(process.constants) == ["g0", "stirrer"]
    # The view holds the process's own objects, so a value edit goes through...
    process.constants["g0"].values.value = 3.5
    assert process.process_variables["g0"].values.value == 3.5
    # ... while adding an entry to the view does not change the process.
    process.constants["extra"] = ProcessVariable.constant("extra", 1.0, "-")
    assert "extra" not in process.process_variables


def test_constants_survive_a_serialization_roundtrip(tmp_path):
    process = _make_minimal_process()
    process.process_variables = {"g0": ProcessVariable.constant("g0", 2.5, "-")}
    out = tmp_path / "data.json"
    save_process_collection(BioProcessCollection(processes={"p1": process}), out)

    loaded = load_process_collection(out).processes["p1"]

    assert loaded.constants["g0"] == ProcessVariable.constant("g0", 2.5, "-")


def test_collection_case_study_fields():
    process = BioProcess(
        metadata=BioProcessMetadata(name="p1", process_type="batch"),
        time_axis=TimeAxis(
            unit="hours", start=0.0, end=24.0, time_reference="inoculation"
        ),
        volume=Volume(initial_volume=1.0, unit="L"),
        reactor_medium=ReactorMedium(name="medium", density=1.0, density_unit="kg/L"),
    )
    cs = BioProcessCollection(
        case_id="ecoli_study",
        organism="Escherichia coli",
        citation="Doe et al. 2024",
        processes={"p1": process},
    )
    assert cs.case_id == "ecoli_study"
    assert cs.organism == "Escherichia coli"
    assert "p1" in cs.processes


def test_collection_case_study_fields_multiple_processes():
    process_a = BioProcess(
        metadata=BioProcessMetadata(name="p1", process_type="batch"),
        time_axis=TimeAxis(
            unit="hours", start=0.0, end=24.0, time_reference="inoculation"
        ),
        volume=Volume(initial_volume=1.0, unit="L"),
        reactor_medium=ReactorMedium(name="medium", density=1.0, density_unit="kg/L"),
    )
    process_b = BioProcess(
        metadata=BioProcessMetadata(name="p2", process_type="fed_batch"),
        time_axis=TimeAxis(
            unit="hours", start=0.0, end=24.0, time_reference="inoculation"
        ),
        volume=Volume(initial_volume=1.0, unit="L"),
        reactor_medium=ReactorMedium(name="medium", density=1.0, density_unit="kg/L"),
    )
    cs = BioProcessCollection(
        case_id="ecoli_study",
        organism="Escherichia coli",
        citation="Doe et al. 2024",
        processes={"p1": process_a, "p2": process_b},
    )
    assert cs.case_id == "ecoli_study"
    assert "p1" in cs.processes
    assert len(cs.processes) == 2


def test_collection_without_case_study_fields_is_loose():
    """BioProcessCollection with all three case fields unset is raw/intermediate
    data — analogous to the deleted CaseStudy vs. loose split."""
    collection = BioProcessCollection()
    assert collection.case_id is None
    assert collection.organism is None
    assert collection.citation is None
    assert collection.metadata is None
    assert collection.processes == {}


# ---------------------------------------------------------------------------
# AugmentedBioProcess
# ---------------------------------------------------------------------------


def _make_minimal_process(name="p1"):
    return BioProcess(
        metadata=BioProcessMetadata(name=name, process_type="batch"),
        time_axis=TimeAxis(
            unit="hours", start=0.0, end=24.0, time_reference="inoculation"
        ),
        volume=Volume(initial_volume=1.0, unit="L"),
        reactor_medium=ReactorMedium(name="medium", density=1.0, density_unit="kg/L"),
    )


def test_augmented_bioprocess_inherits_bioprocess_fields():
    parent = _make_minimal_process("P0")
    child = AugmentedBioProcess(
        metadata=parent.metadata,
        time_axis=parent.time_axis,
        volume=parent.volume,
        reactor_medium=parent.reactor_medium,
        parent_process="P0",
    )
    assert isinstance(child, BioProcess)
    assert isinstance(child, AugmentedBioProcess)
    assert child.parent_process == "P0"
    assert child.time_axis is parent.time_axis
    assert child.process_variables == {}


def test_augmented_bioprocess_parent_process_required():
    with pytest.raises(TypeError):
        AugmentedBioProcess(  # type: ignore[call-arg]
            metadata=BioProcessMetadata(name="c", process_type="batch"),
            time_axis=TimeAxis(
                unit="hours",
                start=0.0,
                end=24.0,
                time_reference="inoculation",
            ),
            volume=Volume(initial_volume=1.0, unit="L"),
            reactor_medium=ReactorMedium(
                name="medium", density=1.0, density_unit="kg/L"
            ),
        )


def test_augmented_bioprocess_serialization_roundtrip(tmp_path):
    parent = _make_minimal_process("P0")
    child = AugmentedBioProcess(
        metadata=BioProcessMetadata(name="P0_aug", process_type="batch"),
        time_axis=parent.time_axis,
        volume=parent.volume,
        reactor_medium=parent.reactor_medium,
        parent_process="P0",
    )
    collection = BioProcessCollection(processes={"P0": parent, "P0_aug": child})
    out = tmp_path / "data.json"
    save_process_collection(collection, out)
    loaded = load_process_collection(out)

    assert isinstance(loaded.processes["P0"], BioProcess)
    assert not isinstance(loaded.processes["P0"], AugmentedBioProcess)
    assert isinstance(loaded.processes["P0_aug"], AugmentedBioProcess)
    assert loaded.processes["P0_aug"].parent_process == "P0"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
