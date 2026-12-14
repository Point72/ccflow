from unittest.mock import patch

import pytest

from ccflow.models import SMTP, Attachment, Email, Message
from ccflow.publishers import EmailPublisher


def test_missing_backend_fails_at_construction():
    with patch.dict("sys.modules", {"emails": None}), pytest.raises(ImportError, match="pip install .*emails"):
        Email(smtp=SMTP(host="localhost"), message=Message(from_="reports@example.org"))


def test_render_and_send():
    pytest.importorskip("emails")
    email = Email(
        smtp=SMTP(host="localhost", port=1025),
        message=Message(from_=("Reports", "reports@example.org"), to_="team@example.org", subject="{{ title }}", content="<p>{{ detail }}</p>"),
        attachments=[Attachment(filename="report.html", data=b"<p>Report</p>")],
    )
    publisher = EmailPublisher(email=email, data={"title": "Orders", "detail": "<east>"})
    with patch("emails.Message") as message:
        publisher()
    assert message.call_args.kwargs["subject"] == "Orders"
    assert message.call_args.kwargs["html"] == "<p>&lt;east&gt;</p>"
    assert message.call_args.kwargs["mail_from"] == ("Reports", "reports@example.org")
    assert message.return_value.send.call_args.kwargs["to"] == "team@example.org"
    assert message.return_value.send.call_args.kwargs["smtp"] == {"host": "localhost", "port": 1025, "fail_silently": False}
    assert message.return_value.attach.call_args.kwargs["data"] == b"<p>Report</p>"
    assert email.message.subject == "{{ title }}"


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


def test_delivery_failure():
    pytest.importorskip("emails")
    email = Email(smtp=SMTP(host="localhost"), message=Message(from_="reports@example.org", content="hello"))
    with patch("emails.Message") as message:
        message.return_value.send.return_value.success = False
        message.return_value.send.return_value.status_code = 550
        with pytest.raises(RuntimeError, match="550"):
            email.send(to="team@example.org")
