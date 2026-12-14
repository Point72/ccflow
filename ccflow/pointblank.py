"""Pointblank checks and final actions for Hydra validation configurations."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, model_validator
from typing_extensions import Self

from .base import BaseModel
from .publisher import BasePublisher

if TYPE_CHECKING:
    import polars as pl

__all__ = ("PublishValidationFailure", "RelativeDrop")


def _require_polars() -> None:
    try:
        import_module("polars")
    except ModuleNotFoundError as exc:
        if exc.name != "polars":
            raise
        raise ImportError("This operation requires Polars. Install it with `pip install 'polars>=1.33'`.") from exc


class RelativeDrop(BaseModel):
    """Compare a nonnegative measure with its previous observation in each group.

    Supply one row per group and ordering key, including history for the first comparison.
    With latest_only, score only the last period in the table. A missing baseline passes.
    """

    column: str
    group_by: str | list[str]
    order_by: str
    max_drop: float = Field(default=0.5, ge=0, le=1)
    latest_only: bool = False

    @model_validator(mode="after")
    def _check_dependencies(self) -> Self:
        _require_polars()
        return self

    @classmethod
    def pre(cls, **kwargs: Any) -> Callable[[pl.DataFrame], pl.DataFrame]:
        """Return a named preprocessing method for Pointblank's report renderer."""
        return cls(**kwargs).__call__

    def __call__(self, data: pl.DataFrame) -> pl.DataFrame:
        import polars as pl

        current = pl.col(self.column)
        previous = current.shift(1).over(self.group_by, order_by=self.order_by)
        frame = data.with_columns(previous.alias("ccflow_previous"))
        if self.latest_only:
            frame = frame.filter(pl.col(self.order_by) == pl.col(self.order_by).max())
        baseline = pl.col("ccflow_previous")
        minimum = baseline - baseline * self.max_drop
        passed = baseline.is_null() | (current >= minimum)
        return frame.with_columns(minimum.alias("ccflow_minimum"), passed.alias("ccflow_passed"))


_SEVERITY = {"warning": 1, "error": 2, "critical": 3}


class PublishValidationFailure(BaseModel):
    """Publish one summary when the run reaches the configured severity.

    By default the payload contains no input rows. Select extract_columns to include
    a bounded sample from failed Polars checks in the failures field.
    """

    publisher: BasePublisher
    min_severity: Literal["warning", "error", "critical"] = "warning"
    extract_columns: list[str] = Field(default_factory=list)
    sample_size: int = Field(default=10, gt=0)

    @model_validator(mode="after")
    def _check_dependencies(self) -> Self:
        try:
            import_module("pointblank.validate")
        except ModuleNotFoundError as exc:
            if exc.name not in {"pointblank", "pointblank.validate"}:
                raise
            raise ImportError("Validation alerts require Pointblank. Install it with `pip install 'pointblank>=1.4'`.") from exc
        if self.extract_columns:
            _require_polars()
        return self

    def __call__(self) -> None:
        from pointblank import get_validation_summary

        summary = get_validation_summary()
        if summary is None:
            raise RuntimeError("PublishValidationFailure must run as a Pointblank final action")
        if _SEVERITY.get(summary["highest_severity"], 0) < _SEVERITY[self.min_severity]:
            return
        publisher = self.publisher.model_copy()
        payload = dict(summary)
        if self.extract_columns:
            payload["failures"] = self._sample(summary["list_failing_steps"])
        publisher.data = payload
        publisher()

    def _sample(self, steps: list[int]) -> list[dict[str, Any]]:
        import polars as pl

        validate = import_module("pointblank.validate")
        get_current = getattr(validate, "_get_current_validation", None)
        validation = get_current() if get_current is not None else None
        if validation is None:
            return []
        rows = []
        for step, frame in validation.get_data_extracts().items():
            if step in steps and isinstance(frame, pl.DataFrame) and set(self.extract_columns).issubset(frame.columns):
                rows.extend(frame.head(self.sample_size - len(rows)).select(self.extract_columns).to_dicts())
                if len(rows) == self.sample_size:
                    break
        return rows
