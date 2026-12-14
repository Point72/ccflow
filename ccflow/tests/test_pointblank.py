import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from ccflow.pointblank import PublishValidationFailure
from ccflow.publishers import LogPublisher


def test_missing_pointblank(monkeypatch):
    monkeypatch.setitem(sys.modules, "pointblank.validate", None)
    with pytest.raises(ImportError, match="pip install .*pointblank"):
        PublishValidationFailure(publisher=LogPublisher())


@pytest.fixture
def pb():
    return pytest.importorskip("pointblank", minversion="1.4.0")


@pytest.fixture
def pl():
    return pytest.importorskip("polars", minversion="1.33.0")


@pytest.mark.usefixtures("pb")
def test_only_samples_require_polars(monkeypatch):
    monkeypatch.setitem(sys.modules, "polars", None)
    PublishValidationFailure(publisher=LogPublisher())
    with pytest.raises(ImportError, match="pip install .*polars"):
        PublishValidationFailure(publisher=LogPublisher(), extract_columns=["region"])


@pytest.mark.parametrize("thresholds,expected", [({}, 0), ({"warning": 1}, 0), ({"error": 1}, 1), ({"critical": 1}, 1)])
def test_publish_once_per_run(thresholds, expected, caplog, pb, pl):
    publisher = LogPublisher(level="warning", logger_name="validation")
    action = PublishValidationFailure(publisher=publisher, min_severity="error")
    validation = pb.Validate(data=pl.DataFrame({"count": [1, 2]}), thresholds=thresholds, final_actions=pb.FinalActions(action))
    validation.col_vals_gt(columns="count", value=2).col_vals_gt(columns="count", value=3).interrogate()
    alerts = [record.msg for record in caplog.records if record.name == "validation"]
    assert len(alerts) == expected
    if expected:
        assert alerts[0]["n_failing_steps"] == 2
    assert publisher.data is None


def test_alert_sample_is_bounded_and_selective(caplog, pb, pl):
    publisher = LogPublisher(level="warning", logger_name="sample")
    action = PublishValidationFailure(publisher=publisher, extract_columns=["region"], sample_size=1)
    data = pl.DataFrame({"region": ["East", "West"], "orders": [2, 3]})
    validation = pb.Validate(data=data, thresholds={"warning": 1}, final_actions=pb.FinalActions(action))
    validation.col_vals_gt(columns="orders", value=10).interrogate()
    assert [record.msg["failures"] for record in caplog.records if record.name == "sample"] == [[{"region": "East"}]]
    with pytest.raises(RuntimeError, match="final action"):
        action()


def test_summary_without_extracts(caplog, pb, pl, monkeypatch):
    monkeypatch.delattr(pb.validate, "_get_current_validation", raising=False)
    publisher = LogPublisher(level="warning", logger_name="summary")
    action = PublishValidationFailure(publisher=publisher, extract_columns=["orders"])
    validation = pb.Validate(data=pl.DataFrame({"orders": [0]}), thresholds={"warning": 1}, final_actions=pb.FinalActions(action))
    validation.col_vals_gt(columns="orders", value=0).interrogate()
    (summary,) = [record.msg for record in caplog.records if record.name == "summary"]
    assert summary["n_failing_steps"] == 1 and summary["failures"] == []


@pytest.mark.usefixtures("pb", "pl")
def test_orders_email(monkeypatch, capsys):
    pytest.importorskip("emails", minversion="1.1.3")
    pytest.importorskip("hydra")
    pytest.importorskip("lerna")

    runner = Path(__file__).parents[1] / "examples" / "pointblank" / "__main__.py"

    def run(*overrides):
        monkeypatch.setattr(sys, "argv", [str(runner), *overrides])
        runpy.run_path(str(runner), run_name="__main__")
        return json.loads(capsys.readouterr().out)[0]

    with patch("emails.Message") as message:
        report = run()
        assert report["n"] == 3 and report["n_failed"] == 1
        message.return_value.send.assert_called_once()
        assert message.call_args.kwargs["subject"] == "[WARNING] Daily order ingestion"
        html = message.call_args.kwargs["html"]
        assert all(value in html for value in ("Europe", "90%", "4,100", "820"))
        assert "North America" not in html
        assert run("vars.max_drop=0.9")["all_passed"]
        message.return_value.send.assert_called_once()
