from pathlib import Path
from unittest.mock import patch

import pytest

from ccflow.publishers import LogPublisher

pl = pytest.importorskip("polars", minversion="1.33.0")


@pytest.fixture
def pb():
    return pytest.importorskip("pointblank", minversion="1.4.0")


def test_relative_drop():
    from ccflow.pointblank import RelativeDrop

    data = pl.DataFrame({"region": ["East", "West", "West", "East", "New"], "day": [2, 1, 2, 1, 2], "orders": [49, 200, 100, 100, 5]})
    check = RelativeDrop(column="orders", group_by="region", order_by="day", max_drop=0.5, latest_only=True)
    result = check(data)
    assert result.select("region", "ccflow_passed").rows() == [("East", False), ("West", True), ("New", True)]
    assert result["ccflow_previous"].to_list() == [100, 200, None]
    assert result["ccflow_minimum"].to_list() == [50, 100, None]
    with pytest.raises(ValueError, match="max_drop"):
        RelativeDrop(column="orders", group_by="region", order_by="day", max_drop=1.1)


@pytest.mark.parametrize("thresholds,expected", [({}, 0), ({"warning": 1}, 0), ({"error": 1}, 1), ({"critical": 1}, 1)])
def test_publish_once_per_run(thresholds, expected, caplog, pb):
    from ccflow.pointblank import PublishValidationFailure

    publisher = LogPublisher(level="warning", logger_name="validation")
    action = PublishValidationFailure(publisher=publisher, min_severity="error")
    validation = pb.Validate(data=pl.DataFrame({"count": [1, 2]}), thresholds=thresholds, final_actions=pb.FinalActions(action))
    validation.col_vals_gt(columns="count", value=2).col_vals_gt(columns="count", value=3).interrogate()
    alerts = [record.msg for record in caplog.records if record.name == "validation"]
    assert len(alerts) == expected
    if expected:
        assert alerts[0]["n_failing_steps"] == 2
    assert publisher.data is None


def test_alert_sample_is_bounded_and_selective(caplog, pb):
    from ccflow.pointblank import PublishValidationFailure

    publisher = LogPublisher(level="warning", logger_name="sample")
    action = PublishValidationFailure(publisher=publisher, extract_columns=["region"], sample_size=1)
    data = pl.DataFrame({"region": ["East", "West"], "orders": [2, 3]})
    validation = pb.Validate(data=data, thresholds={"warning": 1}, final_actions=pb.FinalActions(action))
    validation.col_vals_gt(columns="orders", value=10).interrogate()
    assert [record.msg["failures"] for record in caplog.records if record.name == "sample"] == [[{"region": "East"}]]
    with pytest.raises(RuntimeError, match="final action"):
        action()


@pytest.mark.usefixtures("pb")
def test_orders_email():
    pytest.importorskip("emails", minversion="1.1.3")
    pytest.importorskip("hydra")
    pytest.importorskip("lerna")
    integration = pytest.importorskip("pointblank.integrations.ccflow")

    from ccflow import NullContext
    from ccflow.examples import pointblank as example

    config = Path(example.__file__).with_name("orders.yaml")
    with patch("emails.Message") as message:
        result = integration.ValidationModel(config=config, allow_python=True)(NullContext())
        assert not result.all_passed
        assert result.model_dump(mode="json")["validation"][0]["n_failed"] == 1
        assert result.validation.get_data_extracts()[1]["region"].to_list() == ["Europe"]
        message.return_value.send.assert_called_once()
        assert message.call_args.kwargs["subject"] == "[WARNING] Daily order ingestion"
        html = message.call_args.kwargs["html"]
        assert all(value in html for value in ("Europe", "90%", "4,100", "820"))
        assert "North America" not in html
        healthy = integration.ValidationModel(config=config, allow_python=True, overrides=["vars.max_drop=0.95"])(NullContext())
        assert healthy.all_passed
        message.return_value.send.assert_called_once()
