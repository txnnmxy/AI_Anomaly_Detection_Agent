"""Email alerts: selection rules, recipient checks, email content and sending (fake SMTP server)."""
import pytest

from src import alerts


def insight(day, severity, harmful=True, score=5.0, headline="Orders dropped 50%"):
    return {"day": day, "weekday": "Monday", "severity": severity, "harmful": harmful, "max_abs_score": score,
            "headline": headline, "calendar": None, "investigate": ["checkout or payment errors"],
            "what_changed": [{"text": "Orders: 100 vs. a typical 200 for a Monday (-50%, score -5.0)."}]}


INSIGHTS = [
    insight("2025-03-01", "Critical", score=20),
    insight("2025-03-10", "High", score=9),
    insight("2025-03-12", "Medium", score=5),
    insight("2025-03-13", "High", harmful=False, score=10, headline="Orders spiked 90%"),
]


def test_selects_by_severity_window_and_direction():
    picked = alerts.select_alerts(INSIGHTS, "High", last_days=7)            # window ends 13 Mar
    assert [i["day"] for i in picked] == ["2025-03-10"]                      # Critical is outside 7 days
    all_time = alerts.select_alerts(INSIGHTS, "High", last_days=None)
    assert [i["severity"] for i in all_time] == ["Critical", "High"]         # most severe first
    with_good = alerts.select_alerts(INSIGHTS, "High", last_days=None, harmful_only=False)
    assert len(with_good) == 3


def test_recipient_validation():
    assert alerts.parse_recipients("a@x.com, b@y.org; a@x.com") == ["a@x.com", "b@y.org"]
    with pytest.raises(ValueError, match="valid"):
        alerts.parse_recipients("a@x.com, not-an-email")
    with pytest.raises(ValueError, match="at least one"):
        alerts.parse_recipients("  ")


def test_email_content_is_escaped_and_complete():
    bad = insight("2025-03-10", "High", headline="<script>alert(1)</script>")
    subject, text, html_doc = alerts.build_email([bad], "My <Store>", "Last 7 days")
    assert subject == "[High] 1 unusual day in My <Store>"
    assert "<script>" not in html_doc and "&lt;script&gt;" in html_doc
    assert "Orders: 100 vs. a typical 200" in text and "not confirmed" in text


def test_empty_selection_gives_all_clear():
    subject, _, html_doc = alerts.build_email([], "Store", "Last 7 days")
    assert subject == "No unusual days in Store" and "normal range" in html_doc


def test_config_requires_host_user_and_password(monkeypatch):
    for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "SMTP_PORT", "SMTP_SENDER"):
        monkeypatch.delenv(k, raising=False)
    assert alerts.load_smtp_config({}) is None
    cfg = alerts.load_smtp_config({"smtp": {"host": "h", "user": "u@x.com", "password": "p"}})
    assert cfg["port"] == 465 and cfg["sender"] == "u@x.com"


class FakeSMTP:
    """Stands in for smtplib.SMTP_SSL / SMTP and records what would be sent."""
    sent = []

    def __init__(self, host, port, **kwargs):
        self.host, self.port = host, port

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self, **kwargs):
        self.tls = True

    def login(self, user, password):
        self.user = user

    def send_message(self, msg):
        FakeSMTP.sent.append(msg)


def test_send_builds_a_multipart_message(monkeypatch):
    FakeSMTP.sent = []
    monkeypatch.setattr(alerts.smtplib, "SMTP_SSL", FakeSMTP)
    cfg = {"host": "smtp.test", "port": 465, "user": "me@x.com", "password": "pw", "sender": "Bot <me@x.com>"}
    subject, text, html_doc = alerts.build_email(INSIGHTS[:1], "Store", "All")
    alerts.send_email(cfg, ["a@x.com", "b@x.com"], subject, text, html_doc)
    msg = FakeSMTP.sent[0]
    assert msg["To"] == "a@x.com, b@x.com" and msg["Subject"] == subject
    assert {p.get_content_type() for p in msg.iter_parts()} == {"text/plain", "text/html"}


def test_cli_dry_run_writes_preview(tmp_path, monkeypatch):
    import json
    path = tmp_path / "insights.json"
    path.write_text(json.dumps(INSIGHTS), encoding="utf-8")
    monkeypatch.setattr(alerts, "ROOT", tmp_path)
    (tmp_path / "reports").mkdir()
    assert alerts.main(["--to", "a@x.com", "--insights", str(path), "--days", "0", "--dry-run"]) == 0
    assert "Critical" in (tmp_path / "reports" / "alert_preview.html").read_text(encoding="utf-8")
