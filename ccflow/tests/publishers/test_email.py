from email import policy
from email.parser import BytesParser
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pytest
from pydantic import BaseModel

from ccflow.models import SMTP, Attachment, Email, Message
from ccflow.publisher import BasePublisher, NullPublisher
from ccflow.publishers import CompositePublisher, EmailPublisher, GenericFilePublisher, JSONPublisher, PydanticJSONPublisher


@pytest.fixture
def transport():
    pytest.importorskip("emails")
    with patch("emails.backend.smtp.backend.SMTPBackend.connection_cls") as client:
        yield client


def _attachments(mime):
    return [(part.get_filename(), part.get_payload(decode=True)) for part in mime.walk() if part.is_attachment()]


def test_missing_backend_fails_at_construction():
    with patch.dict("sys.modules", {"emails": None}), pytest.raises(ImportError, match=r"pip install .*emails>=1\.1\.3"):
        Email(smtp=SMTP(host="localhost"), message=Message(from_="reports@example.org"))


def test_render_and_send(transport):
    message = Message(
        from_=("Reports", "reports@example.org"),
        to_=["first@example.org", "second@example.org"],
        cc=[("Team", "team@example.org"), {"name": "Review", "email": "review@example.org"}],
        bcc=["one@example.org", "two@example.org"],
        subject="{{ title }}",
        content="<p>{{ detail }}</p>{{ table|safe }}",
        headers={"X-Report": "orders"},
    )
    restored = Message.model_validate_json(message.model_dump_json())
    assert restored == message
    email = Email(smtp=SMTP(host="localhost", port=1025), message=restored, attachments=[Attachment(filename="report.html", data=b"Report")])
    publisher = EmailPublisher(name="Ignored", email=email, data={"title": "Orders", "detail": "<east>", "table": "<table></table>"})
    publisher()
    assert transport.call_args.kwargs["timeout"] == 30
    transport.return_value.sendmail.assert_called_once()
    envelope = transport.return_value.sendmail.call_args.kwargs
    assert b"\r\n\r\n" in envelope["msg"]
    assert b"\n" not in envelope["msg"].replace(b"\r\n", b"")
    assert envelope["from_addr"] == "reports@example.org"
    assert sorted(envelope["to_addrs"]) == [
        "first@example.org",
        "one@example.org",
        "review@example.org",
        "second@example.org",
        "team@example.org",
        "two@example.org",
    ]
    mime = BytesParser(policy=policy.default).parsebytes(envelope["msg"])
    assert mime["From"] == "Reports <reports@example.org>"
    assert mime["To"] == "first@example.org, second@example.org"
    assert mime["Cc"] == "Team <team@example.org>, Review <review@example.org>"
    assert "Bcc" not in mime
    assert mime["X-Report"] == "orders"
    assert mime["Subject"] == "Orders"
    assert mime.get_body(("html",)).get_content() == "<p>&lt;east&gt;</p><table></table>"
    assert _attachments(mime) == [("report.html", b"Report")]
    assert email.message.subject == "{{ title }}"


def test_model_data_and_path_attachment(transport, tmp_path):
    class Report(BaseModel):
        title: str

    path = tmp_path / "report.txt"
    email = Email(
        smtp=SMTP(host="localhost"),
        message=Message(from_="reports@example.org", to_="team@example.org", content="{{ title }}"),
        attachments=[Attachment(path=path)],
    )
    path.write_bytes(b"report data")
    publisher = EmailPublisher(
        email=email,
        data=Report(title="Orders"),
        name="Report {{ label }}",
        name_params={"label": "{{ literal }}"},
        file_publisher=PydanticJSONPublisher[Report](name="orders"),
    )
    publisher()
    assert publisher.model_dump()["data"] == {"title": "Orders"}
    envelope = transport.return_value.sendmail.call_args.kwargs
    assert envelope["to_addrs"] == ["team@example.org"]
    mime = BytesParser(policy=policy.default).parsebytes(envelope["msg"])
    assert mime["Subject"] == "Report {{ literal }}"
    assert mime.get_body(("html",)).get_content() == "Orders"
    assert dict(_attachments(mime)) == {"report.txt": b"report data", "orders.json": b'{"title":"Orders"}'}
    assert path.exists()
    assert email.message.subject is None


def test_attachment_sources():
    with pytest.raises(ValueError, match="data.*path"):
        Attachment(filename="report.txt")
    with pytest.raises(ValueError, match="data.*path"):
        Attachment(filename="report.txt", data=b"", path="report.txt")
    with pytest.raises(ValueError, match="filename"):
        Attachment(data=b"report")


def test_generated_attachments(transport, tmp_path):
    outputs = []

    class DirectoryPublisher(BasePublisher):
        def __call__(self):
            directory = Path(self.get_name())
            outputs.append(directory)
            directory.mkdir(parents=True)
            (directory / "detail.txt").write_text(self.data)
            return directory

    existing = tmp_path / "summary.txt"
    existing.write_text("original")
    summary = GenericFilePublisher(name=str(tmp_path / "{{ label }}"), name_params={"label": "summary"}, suffix=".txt", data="seed")
    files = CompositePublisher(
        field_publishers={"summary": summary, "details": DirectoryPublisher(), "skip": NullPublisher()},
        root_publisher=JSONPublisher(),
    )
    email = Email(
        smtp=SMTP(host="localhost"),
        message=Message(from_="reports@example.org", to_="team@example.org", content="{{ summary }}"),
        attachments=[Attachment(filename="fixed.txt", data=b"fixed")],
    )
    publisher = EmailPublisher(name="Daily report 12/14/2026", email=email, file_publisher=files)
    for label in ("first", "second"):
        publisher.data = {"summary": label, "details": "details", "skip": 0, "count": 3}
        publisher()
        mime = BytesParser(policy=policy.default).parsebytes(transport.return_value.sendmail.call_args.kwargs["msg"])
        assert mime["Subject"] == "Daily report 12/14/2026"
        attachments = dict(_attachments(mime))
        with ZipFile(BytesIO(attachments.pop("details.zip"))) as archive:
            assert archive.read("detail.txt") == b"details"
        assert attachments == {"fixed.txt": b"fixed", "summary.txt": label.encode(), "attachment.json": b'{"count":3}'}
        assert not outputs[-1].exists()
    assert outputs[0] != outputs[1]
    assert existing.read_text() == "original"
    assert files.data is None and files.name is None
    assert summary.data == "seed" and summary.name == str(tmp_path / "{{ label }}")
    assert len(email.attachments) == 1


def test_attachment_generation_failure(transport):
    outputs = []

    def fail(data, stream):
        outputs.append(Path(stream.name))
        stream.write("partial")
        raise RuntimeError("failed to write")

    email = Email(smtp=SMTP(host="localhost"), message=Message(from_="reports@example.org", to_="team@example.org"))
    publisher = EmailPublisher(email=email, file_publisher=GenericFilePublisher(dump=fail, suffix=".txt"), data={})
    with pytest.raises(RuntimeError, match="failed to write"):
        publisher()
    assert not outputs[0].parent.exists()
    transport.assert_not_called()


def test_preview_and_recipient_override(transport):
    email = Email(smtp=SMTP(host="localhost", timeout=12), message=Message(from_="reports@example.org", content="{{ title }}"))
    assert email.build(render={"title": "Preview"}).html == "Preview"
    with pytest.raises(ValueError, match="recipient"):
        email.send(render={"title": "Report"})
    email.message.bcc = "archive@example.org"
    with pytest.raises(ValueError, match="recipient"):
        email.send(render={"title": "Report"})
    email.message.bcc = None
    email.message.to_ = "default@example.org"
    for empty in ([], ""):
        with pytest.raises(ValueError, match="recipient"):
            email.send(to=empty, render={"title": "Report"})
    transport.assert_not_called()
    email.send(to=("Team", "team@example.org"), render={"title": "Report"})
    assert transport.call_args.kwargs["timeout"] == 12
    assert transport.return_value.sendmail.call_args.kwargs["to_addrs"] == ["team@example.org"]
    assert email.message.to_ == "default@example.org"


def test_sender_and_password():
    pytest.importorskip("emails")
    smtp = SMTP(host="localhost", user="reports@example.org", password="not-a-real-password")
    email = Email(smtp=smtp, message=Message(to_=(None, "team@example.org")))
    assert email.message.to_ == "team@example.org"
    assert email.message.from_ == smtp.user
    assert "not-a-real-password" not in repr(email)
    assert "not-a-real-password" not in email.model_dump_json()
    with pytest.raises(ValueError, match="from_"):
        Email(smtp=SMTP(host="localhost"), message=Message())


def test_delivery_failure(transport):
    email = Email(smtp=SMTP(host="localhost"), message=Message(from_="reports@example.org", content="hello"))
    response = transport.return_value.sendmail.return_value
    response.success = False
    response.status_code = 550
    with pytest.raises(RuntimeError, match="550"):
        email.send(to="team@example.org")
