"""Read forwarded emails from an IMAP inbox and store local analysis results."""

from __future__ import annotations

import hashlib
import imaplib
import json
import os
import re
import sqlite3
import ssl
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from email import policy
from email.message import EmailMessage, Message
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Protocol


TRUE_VALUES = {"1", "true", "yes", "on"}


class AnalysisAgent(Protocol):
    def analyze(
        self,
        *,
        sender: str,
        recipient: str,
        subject: str,
        body: str,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]: ...


class MailboxError(RuntimeError):
    """Raised when mailbox configuration or synchronization fails."""


@dataclass(frozen=True)
class MailboxConfig:
    enabled: bool
    host: str
    port: int
    username: str
    password: str
    folder: str
    poll_interval_seconds: int
    max_messages_per_sync: int
    max_email_bytes: int
    database_path: Path

    @classmethod
    def from_env(cls, project_root: Path) -> MailboxConfig:
        return cls(
            enabled=os.getenv("MAILBOX_ENABLED", "false").lower() in TRUE_VALUES,
            host=os.getenv("IMAP_HOST", "imap.gmail.com").strip(),
            port=int(os.getenv("IMAP_PORT", "993")),
            username=os.getenv("IMAP_USERNAME", "").strip(),
            password=os.getenv("IMAP_APP_PASSWORD", "").replace(" ", ""),
            folder=os.getenv("IMAP_FOLDER", "INBOX").strip(),
            poll_interval_seconds=max(15, int(os.getenv("MAILBOX_POLL_SECONDS", "30"))),
            max_messages_per_sync=max(1, int(os.getenv("MAILBOX_MAX_PER_SYNC", "5"))),
            max_email_bytes=max(1_024, int(os.getenv("MAILBOX_MAX_EMAIL_BYTES", "10485760"))),
            database_path=Path(
                os.getenv("MAILBOX_DATABASE", str(project_root / "state" / "mailbox.sqlite3"))
            ).expanduser(),
        )

    @property
    def configured(self) -> bool:
        return bool(self.host and self.username and self.password and self.folder)


class MailboxStore:
    """Persist analysis results while deliberately excluding complete email bodies."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path.resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS mailbox_analyses (
                    source_key TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL UNIQUE,
                    message_id TEXT,
                    sender TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    received_at TEXT,
                    processed_at TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    phishing_probability REAL NOT NULL,
                    agent_status TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    analysis_json TEXT NOT NULL
                )
                """
            )

    def contains(self, source_key: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM mailbox_analyses WHERE source_key = ?", (source_key,)
            ).fetchone()
        return row is not None

    def save(
        self,
        *,
        source_key: str,
        message_id: str,
        sender: str,
        subject: str,
        received_at: str,
        analysis: dict[str, Any],
    ) -> None:
        processed_at = datetime.now(UTC).isoformat()
        agent = analysis["agent"]
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO mailbox_analyses (
                    source_key, analysis_id, message_id, sender, subject,
                    received_at, processed_at, verdict, risk_level,
                    phishing_probability, agent_status, summary, analysis_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_key,
                    analysis["analysis_id"],
                    message_id,
                    sender,
                    subject,
                    received_at,
                    processed_at,
                    analysis["verdict"],
                    analysis["risk_level"],
                    analysis["phishing_probability"],
                    agent["status"],
                    agent["summary"],
                    json.dumps(analysis, ensure_ascii=False),
                ),
            )

    def list_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT analysis_id, sender, subject, received_at, processed_at,
                       verdict, risk_level, phishing_probability, agent_status, summary
                FROM mailbox_analyses
                ORDER BY processed_at DESC
                LIMIT ?
                """,
                (max(1, min(limit, 100)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_analysis(self, analysis_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT analysis_json FROM mailbox_analyses WHERE analysis_id = ?",
                (analysis_id,),
            ).fetchone()
        return json.loads(row["analysis_json"]) if row else None

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS total FROM mailbox_analyses").fetchone()
        return int(row["total"])


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "head"}:
            self._ignored_depth += 1
        elif tag in {"br", "p", "div", "li", "tr"} and not self._ignored_depth:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "head"} and self._ignored_depth:
            self._ignored_depth -= 1
        elif tag in {"p", "div", "li", "tr"} and not self._ignored_depth:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth:
            self.parts.append(data)

    def text(self) -> str:
        return re.sub(r"\n{3,}", "\n\n", "".join(self.parts)).strip()


def _html_to_text(html: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(html)
    return parser.text()


def _attached_email(message: Message) -> Message | None:
    for part in message.walk():
        filename = (part.get_filename() or "").lower()
        if part.get_content_type() == "message/rfc822":
            payload = part.get_payload()
            if isinstance(payload, list) and payload and isinstance(payload[0], Message):
                return payload[0]
            raw_payload = part.get_payload(decode=True)
            if raw_payload:
                return BytesParser(policy=policy.default).parsebytes(raw_payload)
        if filename.endswith(".eml"):
            raw_payload = part.get_payload(decode=True)
            if raw_payload:
                return BytesParser(policy=policy.default).parsebytes(raw_payload)
    return None


def _message_body(message: Message) -> str:
    plain_parts: list[str] = []
    html_parts: list[str] = []
    parts = message.walk() if message.is_multipart() else [message]
    for part in parts:
        if part.is_multipart() or part.get_content_disposition() == "attachment":
            continue
        content_type = part.get_content_type()
        if content_type not in {"text/plain", "text/html"}:
            continue
        try:
            content = part.get_content()
        except (LookupError, UnicodeError):
            payload = part.get_payload(decode=True) or b""
            content = payload.decode("utf-8", errors="replace")
        if content_type == "text/plain":
            plain_parts.append(str(content))
        else:
            html_parts.append(_html_to_text(str(content)))
    return "\n\n".join(plain_parts or html_parts).strip()


def parse_forwarded_email(raw_message: bytes) -> dict[str, Any]:
    """Return the attached original email when present, otherwise the outer message."""
    outer = BytesParser(policy=policy.default).parsebytes(raw_message)
    selected = _attached_email(outer) or outer
    return {
        "sender": str(selected.get("From", ""))[:500],
        "recipient": str(selected.get("To", ""))[:500],
        "subject": str(selected.get("Subject", ""))[:1_000],
        "body": _message_body(selected)[:100_000],
        "message_id": str(selected.get("Message-ID", ""))[:1_000],
        "received_at": str(selected.get("Date", ""))[:500],
        "headers": {
            name: "\n".join(str(value) for value in selected.get_all(name, []))[:10_000]
            for name in ("Authentication-Results", "ARC-Authentication-Results")
            if selected.get_all(name)
        },
    }


class MailboxCollector:
    def __init__(
        self,
        config: MailboxConfig,
        store: MailboxStore,
        *,
        imap_factory: Callable[..., Any] = imaplib.IMAP4_SSL,
    ) -> None:
        self.config = config
        self.store = store
        self._imap_factory = imap_factory
        self._agent: AnalysisAgent | None = None
        self._stop_event = threading.Event()
        self._sync_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._state_lock = threading.Lock()
        self._last_sync_at: str | None = None
        self._last_error: str | None = None
        self._syncing = False

    def start(self, agent: AnalysisAgent) -> None:
        self._agent = agent
        if not self.config.enabled or not self.config.configured:
            return
        self._thread = threading.Thread(target=self._poll, name="imap-collector", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            if not self.config.enabled:
                state = "disabled"
            elif not self.config.configured:
                state = "misconfigured"
            elif self._syncing:
                state = "syncing"
            elif self._last_error:
                state = "error"
            else:
                state = "ready"
            return {
                "state": state,
                "enabled": self.config.enabled,
                "configured": self.config.configured,
                "address": self.config.username or None,
                "stored_messages": self.store.count(),
                "last_sync_at": self._last_sync_at,
                "last_error": self._last_error,
                "poll_interval_seconds": self.config.poll_interval_seconds,
            }

    def sync_once(self) -> dict[str, Any]:
        if not self.config.enabled:
            raise MailboxError("La collecte IMAP est désactivée.")
        if not self.config.configured:
            raise MailboxError("La configuration IMAP est incomplète.")
        if self._agent is None:
            raise MailboxError("L'agent d'analyse n'est pas initialisé.")
        if not self._sync_lock.acquire(blocking=False):
            return {"status": "busy", "processed": 0, "skipped": 0}

        with self._state_lock:
            self._syncing = True
        try:
            result = self._read_unseen()
            with self._state_lock:
                self._last_sync_at = datetime.now(UTC).isoformat()
                self._last_error = None
            return {"status": "completed", **result}
        except Exception as error:
            with self._state_lock:
                self._last_error = str(error)[:500]
            if isinstance(error, MailboxError):
                raise
            raise MailboxError(f"Synchronisation IMAP impossible : {error}") from error
        finally:
            with self._state_lock:
                self._syncing = False
            self._sync_lock.release()

    def _poll(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.sync_once()
            except MailboxError:
                pass
            self._stop_event.wait(self.config.poll_interval_seconds)

    def _read_unseen(self) -> dict[str, int]:
        processed = 0
        skipped = 0
        context = ssl.create_default_context()
        with self._imap_factory(
            self.config.host,
            self.config.port,
            ssl_context=context,
            timeout=30,
        ) as client:
            client.login(self.config.username, self.config.password)
            status, _ = client.select(self.config.folder)
            if status != "OK":
                raise MailboxError(f"Dossier IMAP inaccessible : {self.config.folder}")
            status, search_data = client.uid("search", None, "UNSEEN")
            if status != "OK":
                raise MailboxError("La recherche des emails non lus a échoué.")
            uids = (search_data[0] or b"").split()[-self.config.max_messages_per_sync :]

            for uid in uids:
                source_key = self._source_key(uid.decode("ascii", errors="replace"))
                if self.store.contains(source_key):
                    client.uid("store", uid, "+FLAGS.SILENT", "(\\Seen)")
                    skipped += 1
                    continue
                status, fetch_data = client.uid("fetch", uid, "(RFC822)")
                if status != "OK":
                    raise MailboxError(f"Impossible de lire l'email UID {uid!r}.")
                raw_message = self._raw_message(fetch_data)
                if len(raw_message) > self.config.max_email_bytes:
                    raise MailboxError(f"Email UID {uid!r} trop volumineux.")
                parsed = parse_forwarded_email(raw_message)
                if not parsed["body"].strip():
                    parsed["body"] = parsed["subject"] or "Message sans contenu textuel"
                analysis = self._agent.analyze(
                    sender=parsed["sender"],
                    recipient=parsed["recipient"],
                    subject=parsed["subject"],
                    body=parsed["body"],
                    headers=parsed["headers"],
                )
                self.store.save(
                    source_key=source_key,
                    message_id=parsed["message_id"],
                    sender=parsed["sender"],
                    subject=parsed["subject"],
                    received_at=parsed["received_at"],
                    analysis=analysis,
                )
                client.uid("store", uid, "+FLAGS.SILENT", "(\\Seen)")
                processed += 1
        return {"processed": processed, "skipped": skipped}

    def _source_key(self, uid: str) -> str:
        identity = f"{self.config.host}|{self.config.username}|{self.config.folder}|{uid}"
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    @staticmethod
    def _raw_message(fetch_data: list[Any]) -> bytes:
        for item in fetch_data:
            if isinstance(item, tuple) and len(item) > 1 and isinstance(item[1], bytes):
                return item[1]
        raise MailboxError("Réponse IMAP sans contenu RFC822.")
