"""Example models for validating a daily order import and publishing one alert."""

import logging
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import polars as pl
from pydantic import Field

from ccflow import BaseModel, BasePublisher, CallableModel, CallableModelGenericType, DateContext, Flow, GenericResult
from ccflow.result.narwhals import NarwhalsDataFrameResult


class DailyOrders(CallableModel):
    """Include the previous observation for each region before selecting the requested day."""

    max_drop: float = Field(default=0.5, ge=0, le=1)

    @Flow.call
    def __call__(self, context: DateContext) -> NarwhalsDataFrameResult:
        orders = pl.DataFrame(
            {
                "region": ["North America", "Europe", "Asia Pacific"] * 2,
                "date": ["2026-12-13"] * 3 + ["2026-12-14"] * 3,
                "orders": [12400, 8200, 5600, 12150, 820, 5900],
            }
        ).with_columns(pl.col("date").str.to_date())
        previous = pl.col("previous_orders")
        allowed_drop = (previous * Decimal(str(self.max_drop))).floor().cast(pl.Int64)
        daily = (
            orders.with_columns(previous_orders=pl.col("orders").shift(1).over("region", order_by="date"))
            .filter(pl.col("date") == context.date)
            .with_columns(minimum_orders=previous - allowed_drop)
        )
        if daily.is_empty():
            raise ValueError(f"No example orders for {context.date}")
        return NarwhalsDataFrameResult(df=daily)


class OrderValidation(CallableModel):
    """Run the packaged Pointblank configuration on the source model's output."""

    source: CallableModelGenericType[DateContext, NarwhalsDataFrameResult]
    validation: Literal["orders"]

    @Flow.call
    def __call__(self, context: DateContext) -> GenericResult[str]:
        from pointblank import hydra_interrogate

        config = Path(__file__).with_name(f"{self.validation}.yaml")
        table = self.source(context).df.to_native()
        result = hydra_interrogate(config, set_tbl=table, allow_python=True)
        return GenericResult[str](value=result.get_json_report())


_SEVERITY = {"warning": 1, "error": 2, "critical": 3}


class PublishValidationFailure(BaseModel):
    """Publish a run summary and optionally sample selected fields from failed checks."""

    publisher: BasePublisher
    min_severity: Literal["warning", "error", "critical"] = "warning"
    extract_columns: list[str] = Field(default_factory=list)
    sample_size: int = Field(default=10, gt=0)

    def __call__(self) -> None:
        from pointblank import get_validation_summary

        summary = get_validation_summary()
        if summary is None:
            raise RuntimeError("PublishValidationFailure must run as a Pointblank final action")
        failed = summary["list_failing_steps"]
        unevaluated = [step for step in failed if summary["dict_n_failed"][step] is None]
        severity = summary["highest_severity"]
        if unevaluated and severity != "critical":
            severity = "error"
        if _SEVERITY.get(severity, 0) < _SEVERITY[self.min_severity]:
            return
        publisher = self.publisher.model_copy()
        payload = dict(summary, highest_severity=severity, unevaluated=unevaluated)
        if self.extract_columns:
            payload["failures"] = self._sample(failed)
        publisher.data = payload
        publisher()

    def _sample(self, steps: list[int]) -> list[dict[str, Any]]:
        """Pointblank exposes the active validation only through a private getter."""
        from pointblank import validate

        get_current = getattr(validate, "_get_current_validation", None)
        validation = get_current() if get_current is not None else None
        if validation is None:
            logging.getLogger(__name__).warning(
                "Cannot sample failed rows: Pointblank did not expose the active validation. Publishing only the summary."
            )
            return []
        rows: list[dict[str, Any]] = []
        for step, frame in validation.get_data_extracts().items():
            if step not in steps or not isinstance(frame, pl.DataFrame):
                continue
            columns = [column for column in frame.columns if column in self.extract_columns]
            for row in frame.select(columns).iter_rows(named=True):
                if row not in rows:
                    rows.append(row)
                    if len(rows) == self.sample_size:
                        return rows
        return rows
