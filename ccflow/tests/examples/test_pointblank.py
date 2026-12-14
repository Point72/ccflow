import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from ccflow import DateContext
from ccflow.publishers import LogPublisher

pytest.importorskip("duckdb")
pl = pytest.importorskip("polars", minversion="1.33.0")
pb = pytest.importorskip("pointblank", minversion="1.4.0")
pytest.importorskip("hydra")
pytest.importorskip("lerna")

from ccflow.examples.pointblank.models import DailyOrders, PublishValidationFailure


def test_whole_order_threshold():
    frame = DailyOrders(max_drop=0.58)(DateContext(date="2026-12-14")).df.to_native()
    assert frame["minimum_orders"].to_list() == [5208, 3444, 2352]


def test_order_alert_diagnostics():
    pytest.importorskip("emails", minversion="1.1.3")
    config = Path(__file__).parents[2] / "examples" / "pointblank" / "orders.yaml"
    orders = DailyOrders()(DateContext(date="2026-12-14")).df.to_native().head(1)

    def alert(frame):
        with patch("emails.Message") as message:
            pb.hydra_interrogate(config, set_tbl=frame, allow_python=True)
            message.return_value.send.assert_called_once()
            return message.call_args.kwargs["html"]

    assert "could not run" in alert(orders.drop("previous_orders"))
    assert "North America" in alert(pl.concat([orders, orders]))
    assert alert(orders.with_columns(orders=0)).count("North America") == 1


@pytest.mark.parametrize("thresholds,expected", [({}, 0), ({"warning": 1}, 0), ({"error": 1}, 1), ({"critical": 1}, 1)])
def test_publish_once_per_run(thresholds, expected, caplog):
    publisher = LogPublisher(level="warning", logger_name="validation")
    action = PublishValidationFailure(publisher=publisher, min_severity="error")
    validation = pb.Validate(data=pl.DataFrame({"count": [1, 2]}), thresholds=thresholds, final_actions=pb.FinalActions(action))
    validation.col_vals_gt(columns="count", value=2).col_vals_gt(columns="count", value=3).interrogate()
    alerts = [record.msg for record in caplog.records if record.name == "validation"]
    assert len(alerts) == expected
    if expected:
        assert alerts[0]["n_failing_steps"] == 2
    assert publisher.data is None


def test_alert_sample_is_bounded_and_selective(caplog):
    publisher = LogPublisher(level="warning", logger_name="sample")
    action = PublishValidationFailure(publisher=publisher, extract_columns=["region"], sample_size=1)
    data = pl.DataFrame({"region": ["East", "West"], "orders": [2, 3]})
    validation = pb.Validate(data=data, thresholds={"warning": 1}, final_actions=pb.FinalActions(action))
    validation.col_vals_gt(columns="orders", value=10).interrogate()
    assert [record.msg["failures"] for record in caplog.records if record.name == "sample"] == [[{"region": "East"}]]
    with pytest.raises(RuntimeError, match="final action"):
        action()


def test_summary_without_extracts(caplog, monkeypatch):
    monkeypatch.delattr(pb.validate, "_get_current_validation", raising=False)
    publisher = LogPublisher(level="warning", logger_name="summary")
    action = PublishValidationFailure(publisher=publisher, extract_columns=["orders"])
    validation = pb.Validate(data=pl.DataFrame({"orders": [0]}), thresholds={"warning": 1}, final_actions=pb.FinalActions(action))
    validation.col_vals_gt(columns="orders", value=0).interrogate()
    (summary,) = [record.msg for record in caplog.records if record.name == "summary"]
    assert summary["n_failing_steps"] == 1 and summary["failures"] == []
    assert "cannot sample" in caplog.text.lower()


def test_orders_email(monkeypatch, capsys, tmp_path):
    pytest.importorskip("emails", minversion="1.1.3")
    monkeypatch.chdir(tmp_path)

    def run(*overrides):
        monkeypatch.setattr(sys, "argv", ["pointblank", *overrides])
        runpy.run_module("ccflow.examples.pointblank", run_name="__main__")
        return json.loads(capsys.readouterr().out)

    with patch("emails.Message") as message:
        report = run()
        assert [step["assertion_type"] for step in report] == ["col_vals_not_null"] * 3 + ["rows_distinct", "col_vals_expr", "col_vals_expr"]
        (failure,) = [step for step in report if not step["all_passed"]]
        assert failure["n"] == 3 and failure["n_failed"] == 1 and "previous" in failure["brief"]
        message.return_value.send.assert_called_once()
        assert message.call_args.kwargs["subject"] == "[WARNING] Daily order ingestion"
        html = message.call_args.kwargs["html"]
        assert all(value in html for value in ("Europe", "90%", "4,100", "820"))
        assert "North America" not in html
        assert all(step["all_passed"] for step in run("orders.max_drop=0.9"))
        assert all(step["all_passed"] for step in run("context.date=2026-12-13"))
        message.return_value.send.assert_called_once()
