"""Email alerts: pick the anomalies worth a message, render a clean HTML email, send it over SMTP.

Credentials are never in the code or the repo. They come from .streamlit/secrets.toml
(git-ignored) or environment variables:

    [smtp]                      # or SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, SMTP_SENDER
    host = "smtp.gmail.com"
    port = 465
    user = "you@gmail.com"
    password = "16-character app password"
    sender = "KPI Anomaly Detector <you@gmail.com>"

    [alerts]
    access_code = "..."         # required by the dashboard before it will send (protects a public app)
    dashboard_url = "https://..."

Scheduled use (e.g. Windows Task Scheduler, every morning):
    python -m src.alerts --to you@example.com --min-severity High --days 1
    python -m src.alerts --to you@example.com --dry-run      # writes reports/alert_preview.html only
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import smtplib
import ssl
import sys
from email.message import EmailMessage
from pathlib import Path
from typing import Mapping

import pandas as pd

from src.config import PROCESSED_DIR, ROOT
from src.explain import INVESTIGATE

SEVERITY_ORDER = ["Low", "Medium", "High", "Critical"]
SEVERITY_COLOR = {"Critical": "#B03A2E", "High": "#D0833A", "Medium": "#B8912F", "Low": "#8F897E"}
EMAIL_RE = re.compile(r"^[^@\s,;]+@[^@\s,;]+\.[A-Za-z]{2,}$")
MAX_RECIPIENTS = 10


# ---------------------------------------------------------------- choose what to send
def select_alerts(insights: list[dict], min_severity: str = "High", last_days: int | None = 7,
                  harmful_only: bool = True, end: pd.Timestamp | None = None) -> list[dict]:
    """Insights at or above `min_severity`, within the last `last_days` days of the data (None = all)."""
    if not insights:
        return []
    floor = SEVERITY_ORDER.index(min_severity)
    end = pd.Timestamp(end) if end is not None else max(pd.Timestamp(i["day"]) for i in insights)
    start = end - pd.Timedelta(days=last_days - 1) if last_days else pd.Timestamp.min
    picked = [i for i in insights
              if SEVERITY_ORDER.index(i["severity"]) >= floor
              and start <= pd.Timestamp(i["day"]) <= end
              and (i["harmful"] or not harmful_only)]
    return sorted(picked, key=lambda i: (-SEVERITY_ORDER.index(i["severity"]), -i["max_abs_score"]))


def parse_recipients(text: str) -> list[str]:
    """Split 'a@x.com, b@y.com' into a list; raise ValueError on anything that isn't an address."""
    parts = [p.strip() for p in re.split(r"[,;\s]+", text or "") if p.strip()]
    if not parts:
        raise ValueError("Add at least one email address.")
    bad = [p for p in parts if not EMAIL_RE.match(p)]
    if bad:
        raise ValueError(f"Not a valid email address: {', '.join(bad)}")
    if len(parts) > MAX_RECIPIENTS:
        raise ValueError(f"At most {MAX_RECIPIENTS} recipients per alert.")
    return list(dict.fromkeys(parts))


# ---------------------------------------------------------------- render
def where_to_look(insight: dict, n: int = 3) -> list[str]:
    """Investigation hints for the harmful moves first: an alert is about the problem, not the good news."""
    ordered = []
    for c in sorted(insight["what_changed"], key=lambda c: not c.get("harmful", True)):
        for item in INVESTIGATE.get((c.get("metric"), c.get("direction")), []):
            if item not in ordered:
                ordered.append(item)
    ordered += [x for x in insight["investigate"] if x not in ordered]
    return ordered[:n]


def build_email(alerts: list[dict], source: str, period: str, dashboard_url: str | None = None):
    """Return (subject, plain_text, html) for a list of selected insights."""
    e = html.escape
    n = len(alerts)
    worst = alerts[0]["severity"] if alerts else None
    subject = (f"[{worst}] {n} unusual day{'s' if n != 1 else ''} in {source}" if alerts
               else f"No unusual days in {source}")

    lines = [subject, period, ""]
    for a in alerts:
        lines.append(f"{a['day']} ({a['weekday']}) - {a['severity']}: {a['headline']}")
        lines += [f"  - {c['text']}" for c in a["what_changed"][:4]]
        if a["investigate"]:
            lines.append("  Where to look: " + "; ".join(where_to_look(a)))
        lines.append("")
    lines.append("Possible causes are suggestions to investigate, not confirmed findings.")
    if dashboard_url:
        lines.append(f"Open the dashboard: {dashboard_url}")
    text = "\n".join(lines)

    cards = []
    for a in alerts:
        color = SEVERITY_COLOR[a["severity"]]
        changes = "".join(f'<li style="margin:0 0 4px">{e(c["text"])}</li>' for c in a["what_changed"][:4])
        look = " · ".join(e(x) for x in where_to_look(a))
        cal = (f'<p style="margin:8px 0 0;color:#8A6D3B;font-style:italic;font-size:13px">{e(a["calendar"])}</p>'
               if a.get("calendar") else "")
        cards.append(f"""
        <tr><td style="padding:0 0 14px">
          <table role="presentation" width="100%" cellpadding="0" cellspacing="0"
                 style="background:#FFFFFF;border:1px solid #E8E3D9;border-radius:14px;border-left:3px solid {color}">
            <tr><td style="padding:16px 18px">
              <p style="margin:0;font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:#A49E93">
                {e(a['weekday'])} · {e(a['day'])} &nbsp;
                <span style="color:{color};font-weight:600">◆ {e(a['severity'])}</span></p>
              <p style="margin:6px 0 10px;font-family:Georgia,serif;font-size:20px;color:#1C1A17">{e(a['headline'])}</p>
              <ul style="margin:0;padding-left:18px;color:#4A463F;font-size:14px;line-height:1.5">{changes}</ul>
              {cal}
              {f'<p style="margin:10px 0 0;font-size:13px;color:#6B665D"><b>Where to look:</b> {look}</p>' if look else ''}
            </td></tr>
          </table>
        </td></tr>""")
    body = "".join(cards) or ('<tr><td style="padding:8px 0 16px;color:#6B665D;font-size:15px">'
                              'Every monitored metric stayed inside its normal range.</td></tr>')
    button = (f'<p style="margin:8px 0 0"><a href="{e(dashboard_url)}" style="display:inline-block;background:#A8874F;'
              f'color:#FFFFFF;text-decoration:none;padding:10px 18px;border-radius:999px;font-size:14px">'
              f'Open the dashboard</a></p>' if dashboard_url else "")
    html_doc = f"""<!DOCTYPE html><html><body style="margin:0;background:#F6F4EF">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:#F6F4EF">
  <tr><td align="center" style="padding:28px 12px">
    <table role="presentation" width="600" cellpadding="0" cellspacing="0"
           style="max-width:600px;width:100%;font-family:Segoe UI,Helvetica,Arial,sans-serif">
      <tr><td style="padding:0 0 18px">
        <p style="margin:0;font-size:11px;letter-spacing:.2em;text-transform:uppercase;color:#A8874F;font-weight:600">
          KPI Anomaly Detector · Alert</p>
        <p style="margin:6px 0 4px;font-family:Georgia,serif;font-size:28px;color:#1C1A17">{e(subject)}</p>
        <p style="margin:0;color:#6B665D;font-size:14px">{e(period)}</p>
      </td></tr>
      {body}
      <tr><td style="padding:6px 0 0;color:#A49E93;font-size:12px;line-height:1.5">
        Each day is compared with the same weekday over the previous four weeks. Possible causes are
        suggestions to investigate, not confirmed findings.{button}
      </td></tr>
    </table>
  </td></tr>
</table></body></html>"""
    return subject, text, html_doc


# ---------------------------------------------------------------- send
def load_smtp_config(secrets: Mapping | None = None) -> dict | None:
    """SMTP settings from a secrets mapping (st.secrets) or environment variables; None if incomplete."""
    smtp = dict(secrets.get("smtp", {})) if secrets else {}
    cfg = {
        "host": smtp.get("host") or os.getenv("SMTP_HOST"),
        "port": int(smtp.get("port") or os.getenv("SMTP_PORT") or 465),
        "user": smtp.get("user") or os.getenv("SMTP_USER"),
        "password": smtp.get("password") or os.getenv("SMTP_PASSWORD"),
    }
    cfg["sender"] = smtp.get("sender") or os.getenv("SMTP_SENDER") or cfg["user"]
    return cfg if all(cfg[k] for k in ("host", "user", "password")) else None


def send_email(cfg: dict, to: list[str], subject: str, text: str, html_body: str, timeout: int = 20) -> None:
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, cfg["sender"], ", ".join(to)
    msg.set_content(text)
    msg.add_alternative(html_body, subtype="html")
    context = ssl.create_default_context()
    if cfg["port"] == 465:
        with smtplib.SMTP_SSL(cfg["host"], cfg["port"], context=context, timeout=timeout) as s:
            s.login(cfg["user"], cfg["password"])
            s.send_message(msg)
    else:  # 587 and friends: plain connection upgraded with STARTTLS
        with smtplib.SMTP(cfg["host"], cfg["port"], timeout=timeout) as s:
            s.starttls(context=context)
            s.login(cfg["user"], cfg["password"])
            s.send_message(msg)


def friendly_error(exc: Exception) -> str:
    if isinstance(exc, smtplib.SMTPAuthenticationError):
        return "The mail server rejected the login. For Gmail, use an App Password, not your normal password."
    if isinstance(exc, (smtplib.SMTPConnectError, TimeoutError, OSError)):
        return "Couldn't reach the mail server. Check the host, port and your internet connection."
    return f"Sending failed: {exc}"


def read_secrets_file() -> dict:
    path = ROOT / ".streamlit" / "secrets.toml"
    if not path.exists():
        return {}
    import tomllib
    return tomllib.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- command line
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Email the latest KPI anomalies.")
    p.add_argument("--to", required=True, help="recipient(s), comma-separated")
    p.add_argument("--min-severity", default="High", choices=SEVERITY_ORDER)
    p.add_argument("--days", type=int, default=7, help="look at the last N days of data (0 = all)")
    p.add_argument("--all-directions", action="store_true", help="include good surprises, e.g. sales spikes")
    p.add_argument("--insights", default=str(PROCESSED_DIR / "insights.json"))
    p.add_argument("--source", default="Olist e-commerce KPIs")
    p.add_argument("--dry-run", action="store_true", help="write reports/alert_preview.html instead of sending")
    p.add_argument("--send-when-empty", action="store_true", help="also send an all-clear email")
    a = p.parse_args(argv)

    insights = json.loads(Path(a.insights).read_text(encoding="utf-8"))
    picked = select_alerts(insights, a.min_severity, a.days or None, not a.all_directions)
    end = max(pd.Timestamp(i["day"]) for i in insights) if insights else pd.Timestamp.today()
    period = (f"Last {a.days} day{'s' if a.days != 1 else ''} of data, to {end:%d %b %Y}" if a.days
              else "Whole period") + f" · severity {a.min_severity} and above"
    secrets = read_secrets_file()
    subject, text, html_doc = build_email(picked, a.source, period,
                                          (secrets.get("alerts") or {}).get("dashboard_url"))
    print(f"{len(picked)} alert(s) selected: {subject}")

    if a.dry_run:
        out = ROOT / "reports" / "alert_preview.html"
        out.write_text(html_doc, encoding="utf-8")
        print(f"Preview written to {out}")
        return 0
    if not picked and not a.send_when_empty:
        print("Nothing to send.")
        return 0
    cfg = load_smtp_config(secrets)
    if cfg is None:
        print("No SMTP settings found. Add [smtp] to .streamlit/secrets.toml or set SMTP_* variables.")
        return 2
    try:
        send_email(cfg, parse_recipients(a.to), subject, text, html_doc)
    except (ValueError, smtplib.SMTPException, OSError) as exc:
        print(friendly_error(exc) if not isinstance(exc, ValueError) else exc)
        return 1
    print("Sent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
