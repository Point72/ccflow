"""Configure SMTP delivery, HTML messages, and attachments."""

from importlib import import_module
from pathlib import Path
from typing import Annotated, Any

from jinja2 import StrictUndefined, Template
from pydantic import AfterValidator, BeforeValidator, Field, SecretStr, field_serializer, field_validator, model_validator
from typing_extensions import Self, TypedDict

from ..base import BaseModel
from ..exttypes import JinjaTemplate

__all__ = ("SMTP", "Attachment", "Email", "Message")


class NamedAddress(TypedDict):
    name: str | None
    email: str


def _parse_address(address: Any) -> Any:
    if isinstance(address, dict) and "email" in address:
        return address.get("name"), address["email"]
    return address


def _normalize_address(address: str | tuple[str | None, str]) -> str | tuple[str | None, str]:
    return address[1] if isinstance(address, tuple) and not address[0] else address


def _serialize_address(address: str | tuple[str | None, str]) -> str | NamedAddress:
    return {"name": address[0], "email": address[1]} if isinstance(address, tuple) else address


Address = Annotated[
    str | Annotated[tuple[str | None, str], Field(strict=True)],
    BeforeValidator(_parse_address),
    AfterValidator(_normalize_address),
]
Recipients = list[Address] | Address


class Message(BaseModel):
    """HTML message with optional Jinja templates.

    Use a string, a Python (name, email) tuple or a mapping with name and email keys for one address.
    Lists always specify multiple recipients. HTML values are escaped by default. Use ``{{ value|safe }}`` only for trusted HTML.
    """

    content: JinjaTemplate | None = None
    subject: JinjaTemplate | None = None
    from_: Address | None = None
    to_: Recipients | None = None
    cc: Recipients | None = None
    bcc: Recipients | None = None
    headers: dict[str, str] = Field(default_factory=dict)

    @field_serializer("from_", "to_", "cc", "bcc", when_used="json-unless-none")
    def _serialize_addresses(self, value: Recipients) -> str | NamedAddress | list[str | NamedAddress]:
        if isinstance(value, list):
            return [_serialize_address(address) for address in value]
        return _serialize_address(value)

    @field_validator("headers")
    @classmethod
    def _validate_headers(cls, headers: dict[str, str]) -> dict[str, str]:
        if any(key.lower() == "bcc" for key in headers):
            raise ValueError("Use message.bcc for blind recipients instead of a Bcc header")
        return headers


class SMTP(BaseModel):
    """SMTP connection settings. Use tls for STARTTLS or ssl for implicit TLS."""

    host: str
    port: int = Field(default=25, ge=1, le=65535)
    user: str | None = None
    password: SecretStr | None = Field(default=None, repr=False)
    tls: bool = False
    ssl: bool = False
    timeout: int = Field(default=30, gt=0)


class Attachment(BaseModel):
    """Attach named bytes or a file read at build time. The filename defaults to the file's basename."""

    filename: str | None = Field(default=None, min_length=1)
    content_disposition: str = "attachment"
    data: bytes | None = None
    path: Path | None = None

    @model_validator(mode="after")
    def _validate_source(self) -> Self:
        if (self.data is None) == (self.path is None):
            raise ValueError("Provide exactly one of data or path")
        if self.filename is None:
            if self.path is None:
                raise ValueError("A filename is required for attachment data")
            self.filename = self.path.name
        return self


class Email(BaseModel):
    message: Message
    smtp: SMTP
    attachments: list[Attachment] | None = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_email(self) -> Self:
        try:
            import_module("emails")
        except ModuleNotFoundError as exc:
            if exc.name != "emails":
                raise
            raise ImportError("Email requires the optional 'emails' package. Install it with `pip install 'emails>=1.1.3'`.") from exc

        if not self.message.from_:
            if not self.smtp.user:
                raise ValueError("Either message.from_ or smtp.user must be set")
            self.message = self.message.model_copy(update={"from_": self.smtp.user})
        return self

    def build(self, to: Recipients | None = None, render: dict[str, Any] | None = None, *, default_subject: str = "") -> Any:
        """Render a fresh message for preview without connecting to SMTP."""
        from emails import Message as EmailMessage

        recipient = self.message.to_ if to is None else Message(to_=to).to_
        if to is not None and not recipient:
            raise ValueError("Explicit recipient list cannot be empty")
        values = render or {}
        subject = default_subject if self.message.subject is None else Template(self.message.subject, undefined=StrictUndefined).render(values)
        html = Template(self.message.content or "", autoescape=True, undefined=StrictUndefined).render(values)
        message = EmailMessage(
            html=html,
            subject=subject,
            mail_from=self.message.from_,
            mail_to=recipient,
            cc=self.message.cc,
            bcc=self.message.bcc,
            headers=self.message.headers.copy(),
        )
        for attachment in self.attachments or ():
            data = attachment.path.read_bytes() if attachment.path is not None else attachment.data
            message.attach(filename=attachment.filename, content_disposition=attachment.content_disposition, data=data)
        return message

    def send(self, to: Recipients | None = None, render: dict[str, Any] | None = None, *, default_subject: str = "") -> Any:
        """Require a To recipient, either configured or supplied as an override."""
        if to is None and not self.message.to_:
            raise ValueError("At least one To recipient is required")
        message = self.build(to=to, render=render, default_subject=default_subject)
        recipients = message.get_recipients_emails()
        if not recipients or not all(recipients):
            raise ValueError("At least one nonempty recipient is required")
        settings = self.smtp.model_dump(exclude={"type_", "password"}, exclude_none=True)
        if self.smtp.password is not None:
            settings["password"] = self.smtp.password.get_secret_value()
        response = message.send(smtp={**settings, "fail_silently": False})
        if not response.success:
            raise RuntimeError(f"SMTP delivery failed (status {response.status_code})")
        return response
