from collections.abc import Iterator, Mapping
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from pydantic import BaseModel as PydanticBaseModel, SerializeAsAny, ValidationError
from typing_extensions import override

from ..exttypes import JinjaTemplate
from ..models.email import Attachment, Email
from ..publisher import _PUBLISH_DIRECTORY, BasePublisher

__all__ = ("EmailPublisher",)


def _attachments(output: Any) -> Iterator[Attachment]:
    if output is None:
        return
    if isinstance(output, Mapping):
        for value in output.values():
            yield from _attachments(value)
        return
    path = Path(output)
    if path.is_dir():
        buffer = BytesIO()
        with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
            for file in sorted(path.rglob("*")):
                if file.is_file() and not file.is_symlink():
                    archive.write(file, file.relative_to(path))
        yield Attachment(filename=f"{path.name}.zip", data=buffer.getvalue())
    else:
        yield Attachment(filename=path.name, data=path.read_bytes())


class EmailPublisher(BasePublisher):
    """Render one email from a mapping or model. The rendered publisher name supplies an absent subject.

    An optional file publisher can return a file, a directory to zip, a mapping of outputs or None.
    An unnamed file publisher uses "attachment" as its base name, independent of the email subject.
    Use get_name() to write into the temporary directory for this call. Absolute names use their basename.
    """

    email: Email
    data: dict[str, Any] | SerializeAsAny[PydanticBaseModel] | None = None
    file_publisher: BasePublisher | None = None

    def _publish_files(self, values: dict[str, Any]) -> list[Attachment]:
        if self.file_publisher is None:
            return []
        publisher = self.file_publisher.model_copy(deep=True)
        publisher.name = publisher.name or JinjaTemplate("attachment")
        publisher.name_params = {**self.name_params, **publisher.name_params}
        try:
            publisher.data = values
        except ValidationError:
            if not isinstance(self.data, PydanticBaseModel):
                raise
            publisher.data = self.data
        with TemporaryDirectory() as directory:
            token = _PUBLISH_DIRECTORY.set(Path(directory))
            try:
                return list(_attachments(publisher()))
            finally:
                _PUBLISH_DIRECTORY.reset(token)

    @override
    def __call__(self) -> Any:
        if self.data is None:
            raise ValueError("'data' field must be set before publishing")
        values = self.data.model_dump() if isinstance(self.data, PydanticBaseModel) else self.data
        subject = self.get_name() if self.email.message.subject is None and self.name else ""
        email = self.email
        generated = self._publish_files(values)
        if generated:
            email = email.model_copy(update={"attachments": [*(email.attachments or ()), *generated]})
        return email.send(render=values, default_subject=subject)
