"""Configure SMTP delivery, HTML messages, and attachments."""

from importlib import import_module
from typing import Any

from jinja2 import StrictUndefined, Template
from pydantic import Field, SecretStr, field_validator, model_validator
from typing_extensions import Self

from ..base import BaseModel
from ..exttypes import JinjaTemplate

__all__ = ("SMTP", "Attachment", "Email", "Message")

Address = str | tuple[str | None, str]


class Message(BaseModel):
    """HTML message with optional Jinja templates. Addresses accept an email or a (name, email) pair."""

    content: JinjaTemplate | None = None
    subject: JinjaTemplate | None = None
    from_: Address | None = None
    to_: Address | None = None
    cc: Address | None = None
    bcc: Address | None = None

    @field_validator("from_", "to_", "cc", "bcc")
    @classmethod
    def _normalize_address(cls, address: Address | None) -> Address | None:
        if isinstance(address, tuple) and not address[0]:
            return address[1]
        return address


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
    filename: str
    content_disposition: str = "attachment"
    data: bytes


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
            raise ImportError("Email requires the optional 'emails' package. Install it with `pip install 'emails>=1.1'`.") from exc

        if not self.message.from_:
            if not self.smtp.user:
                raise ValueError("Either message.from_ or smtp.user must be set")
            self.message = self.message.model_copy(update={"from_": self.smtp.user})
        return self

    def send(self, to: Address | list[Address] | None = None, render: dict[str, Any] | None = None) -> Any:
        """Send to the supplied recipients, the configured recipient, or the sender, in that order."""
        from emails import Message as EmailMessage

        recipient = to or self.message.to_ or self.message.from_
        values = render or {}
        subject = Template(self.message.subject or "", undefined=StrictUndefined).render(values)
        html = Template(self.message.content or "", autoescape=True, undefined=StrictUndefined).render(values)
        message = EmailMessage(html=html, subject=subject, mail_from=self.message.from_, mail_to=recipient, cc=self.message.cc, bcc=self.message.bcc)
        for attachment in self.attachments or ():
            message.attach(filename=attachment.filename, content_disposition=attachment.content_disposition, data=attachment.data)

        settings = self.smtp.model_dump(exclude={"type_", "password"}, exclude_none=True, exclude_unset=True)
        if self.smtp.password is not None:
            settings["password"] = self.smtp.password.get_secret_value()
        response = message.send(to=recipient, smtp={**settings, "fail_silently": False})
        if not response.success:
            raise RuntimeError(f"SMTP delivery failed (status {response.status_code})")
        return response
