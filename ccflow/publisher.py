import abc
from contextvars import ContextVar
from pathlib import Path
from typing import Any, TypeVar

from pydantic import ConfigDict, Field
from typing_extensions import override

from .base import BaseModel
from .exttypes import JinjaTemplate

__all__ = ("BasePublisher", "NullPublisher", "PublisherType")

_PUBLISH_DIRECTORY: ContextVar[Path | None] = ContextVar("ccflow_publish_directory", default=None)


class BasePublisher(BaseModel, abc.ABC):
    """A publisher is a configurable object (flow base model) that knows how to "publish" typed python objects.

    We use pydantic's type declarations to define the "type" of data that the publisher knows how to publish.
    The naming convention for publishers is WhatWherePublisher or just WherePublisher if Any type is supported.
    """

    model_config = ConfigDict(
        # Want to validate assignment so that when new data is set on a publisher, validation gets applied
        validate_assignment=True,
        # Many publishers will require arbitrary types set on data
        arbitrary_types_allowed=True,
    )
    name: JinjaTemplate = Field(None, description="The 'name' by which to publish that data element")
    name_params: dict[str, Any] = Field(default_factory=dict, description="The parameters for the name template")
    data: Any = Field(None, description="The data we are going to publish")

    def get_name(self):
        """Get the name with the template parameters filled in."""
        if not self.name:
            raise ValueError("Name must be set")
        name = self.name.template.render(**self.name_params)
        directory = _PUBLISH_DIRECTORY.get()
        if directory is None:
            return name
        path = Path(name)
        if not path.name or ".." in path.parts:
            raise ValueError(f"Invalid publisher output name: {name!r}")
        return str(directory / (path.name if path.is_absolute() else path))

    @abc.abstractmethod
    def __call__(self) -> Any:
        """Publish the data."""


PublisherType = TypeVar("PublisherType", bound=BasePublisher)


class NullPublisher(BasePublisher):
    """A publisher which does nothing!"""

    @override
    def __call__(self) -> Any:
        pass
