import pytest

from hybrax.format.dataclasses import (
    BioProcess,
    BioProcessCollection,
    BioProcessMetadata,
    ProcessVariable,
    ReactorMedium,
    ReactorMediumComponent,
    StaticVariable,
    TimeAxis,
    Volume,
)
from hybrax.train.validate import validate_for_training


def _collection_with_pv_named_like_reactor_component() -> BioProcessCollection:
    process = BioProcess(
        metadata=BioProcessMetadata(name="run1", process_type="batch"),
        time_axis=TimeAxis(unit="h", start=0.0, end=4.0, time_reference="start"),
        volume=Volume(initial_volume=1.0, unit="L"),
        reactor_medium=ReactorMedium(
            name="rm",
            components={
                "biomass": ReactorMediumComponent(
                    "biomass", "g/L", StaticVariable(0.1)
                ),
                "glucose": ReactorMediumComponent(
                    "glucose", "g/L", StaticVariable(10.0)
                ),
            },
        ),
        process_variables={
            "glucose": ProcessVariable(
                "glucose", "g/L", is_controlled=True, values=StaticVariable(10.0)
            )
        },
    )
    return BioProcessCollection(
        case_id="cs1", organism="E. coli", citation="", processes={"run1": process}
    )


def test_validate_for_training_rejects_reactor_component_pv_name_collision():
    collection = _collection_with_pv_named_like_reactor_component()

    report = validate_for_training(collection)
    assert report["run1"]["ok"] is False
    failures = [msg for ok, msg in report["run1"]["messages"] if not ok]
    assert any("'glucose' appears in both" in msg for msg in failures)

    with pytest.raises(
        ValueError,
        match="'glucose' appears in both name_modeled_RMCs and name_controlled_PVs",
    ):
        validate_for_training(collection, strict=True)
