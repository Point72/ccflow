from typing import Any

from typing_extensions import override

from ..models.email import Email
from ..publisher import BasePublisher

__all__ = ("EmailPublisher",)


class EmailPublisher(BasePublisher):
    """Render the subject and HTML body with the published mapping and send one email."""

    email: Email
    data: dict[str, Any] | None = None

    @override
    def __call__(self) -> Any:
        if self.data is None:
            raise ValueError("'data' field must be set before publishing")
        return self.email.send(render=self.data)
