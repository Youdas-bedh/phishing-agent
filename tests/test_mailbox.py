from __future__ import annotations

import sqlite3
import tempfile
import unittest
from email.message import EmailMessage
from pathlib import Path

from src.integrations.mailbox import (
    MailboxCollector,
    MailboxConfig,
    MailboxStore,
    parse_forwarded_email,
)
from src.agents.phishing_agent import PhishingAnalysisAgent
from src.agents.ollama_agent import OllamaPhishingAgent


def forwarded_message() -> bytes:
    original = EmailMessage()
    original["From"] = "Fraudster <security@micr0soft-alert.example>"
    original["To"] = "victim@example.com"
    original["Subject"] = "Compte suspendu"
    original["Message-ID"] = "<original@example.com>"
    original["Date"] = "Sun, 06 Sep 2026 12:00:00 +0000"
    original["Authentication-Results"] = (
        "mx.example.net; spf=pass; dkim=pass; dmarc=pass"
    )
    original.set_content("Confirmez votre mot de passe sur http://198.51.100.42/verify")

    outer = EmailMessage()
    outer["From"] = "Owner <analysis-owner@example.com>"
    outer["To"] = "analyse-phishing@example.com"
    outer["Subject"] = "Fwd: suspicious"
    outer.set_content("Message à analyser en pièce jointe.")
    outer.add_attachment(original)
    return outer.as_bytes()


class FakeAgent:
    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def analyze(self, **email: str) -> dict[str, object]:
        self.calls.append(email)
        return {
            "analysis_id": "analysis-1",
            "verdict": "phishing",
            "baseline_verdict": "phishing",
            "decision_source": "ollama_agent",
            "risk_level": "critical",
            "phishing_probability": 0.93,
            "decision_threshold": 0.2,
            "signals": [],
            "evidence": [],
            "recommendations": ["Supprimer le message."],
            "model": {"name": "test", "created_at_utc": None},
            "agent": {
                "status": "completed",
                "model": "fake",
                "summary": "Phishing détecté.",
                "reasoning": ["Signal de test."],
                "recommended_action": "Supprimer le message.",
                "confidence": "high",
                "tools_used": ["fake"],
                "latency_ms": 1.0,
                "detail": None,
            },
            "latency_ms": 1.0,
        }


class FakeIMAP:
    def __init__(self, raw_message: bytes) -> None:
        self.raw_message = raw_message
        self.seen: list[bytes] = []

    def __enter__(self) -> FakeIMAP:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def login(self, username: str, password: str) -> tuple[str, list[bytes]]:
        return "OK", [b"authenticated"]

    def select(self, folder: str) -> tuple[str, list[bytes]]:
        return "OK", [b"1"]

    def uid(self, command: str, *args: object) -> tuple[str, list[object]]:
        if command == "search":
            return "OK", [b"101"]
        if command == "fetch":
            return "OK", [(b"101 (RFC822 {100})", self.raw_message), b")"]
        if command == "store":
            self.seen.append(args[0])
            return "OK", [b""]
        raise AssertionError(f"Commande IMAP inattendue : {command}")


class MailboxTests(unittest.TestCase):
    def test_parser_prefers_attached_original_email(self) -> None:
        parsed = parse_forwarded_email(forwarded_message())
        self.assertIn("security@micr0soft-alert.example", parsed["sender"])
        self.assertEqual(parsed["subject"], "Compte suspendu")
        self.assertIn("mot de passe", parsed["body"])
        self.assertIn("dkim=pass", parsed["headers"]["Authentication-Results"])

    def test_collector_analyzes_once_and_does_not_store_body(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "mailbox.sqlite3"
            config = MailboxConfig(
                enabled=True,
                host="imap.example.com",
                port=993,
                username="analyse@example.com",
                password="app-password",
                folder="INBOX",
                poll_interval_seconds=30,
                max_messages_per_sync=5,
                max_email_bytes=1_000_000,
                database_path=database_path,
            )
            store = MailboxStore(database_path)
            fake_imap = FakeIMAP(forwarded_message())
            agent = FakeAgent()
            collector = MailboxCollector(
                config,
                store,
                imap_factory=lambda *args, **kwargs: fake_imap,
            )
            collector._agent = agent

            first = collector.sync_once()
            second = collector.sync_once()

            self.assertEqual(first["processed"], 1)
            self.assertEqual(second["skipped"], 1)
            self.assertEqual(len(agent.calls), 1)
            self.assertEqual(store.count(), 1)
            self.assertEqual(store.get_analysis("analysis-1")["verdict"], "phishing")
            with sqlite3.connect(database_path) as connection:
                dump = " ".join(str(value) for row in connection.iterdump() for value in [row])
            self.assertNotIn("Confirmez votre mot de passe", dump)

    def test_three_level_decision_policy(self) -> None:
        detector = object.__new__(PhishingAnalysisAgent)
        detector.review_threshold = 0.50
        detector.phishing_threshold = 0.90
        detector.trusted_auth_servers = {"mx.google.com"}
        unknown = {"spf": "unknown", "dkim": "unknown", "dmarc": "unknown"}
        verified = {"spf": "pass", "dkim": "pass", "dmarc": "pass"}

        self.assertEqual(detector._verdict(0.84, [], unknown), "suspicious")
        self.assertEqual(detector._verdict(0.84, [], verified), "legitimate")
        self.assertEqual(detector._verdict(0.93, [], unknown), "phishing")
        self.assertEqual(
            detector._verdict(
                0.60,
                [{"code": "links"}, {"code": "credentials"}],
                unknown,
            ),
            "suspicious",
        )
        self.assertEqual(
            detector._verdict(
                0.60,
                [{"code": "links"}, {"code": "ip_link"}],
                unknown,
            ),
            "phishing",
        )
        result = {
            "verdict": "suspicious",
            "baseline_verdict": "suspicious",
            "phishing_probability": 0.84,
            "signals": [],
            "risk_level": "elevated",
            "recommendations": [],
        }
        detector.apply_agent_verdict(result, "legitimate")
        self.assertEqual(result["verdict"], "legitimate")
        self.assertEqual(result["baseline_verdict"], "suspicious")
        self.assertEqual(result["decision_source"], "ollama_agent")
        self.assertEqual(result["risk_level"], "low")

    def test_authentication_only_trusts_configured_server(self) -> None:
        detector = object.__new__(PhishingAnalysisAgent)
        detector.trusted_auth_servers = {"mx.google.com"}
        forged = detector._authentication(
            {"Authentication-Results": "attacker.example; spf=pass; dkim=pass; dmarc=pass"}
        )
        trusted = detector._authentication(
            {"Authentication-Results": "mx.google.com; spf=pass; dkim=pass; dmarc=pass"}
        )
        self.assertEqual(forged, {"spf": "unknown", "dkim": "unknown", "dmarc": "unknown"})
        self.assertEqual(trusted, {"spf": "pass", "dkim": "pass", "dmarc": "pass"})

    def test_semantic_agent_can_override_biased_baseline(self) -> None:
        semantic = {
            "verdict": "legitimate",
            "reason": "Communication cohérente.",
            "confidence": "high",
        }
        adjudication = {"verdict": "suspicious"}
        result = {"signals": [], "baseline_verdict": "suspicious"}
        self.assertEqual(
            OllamaPhishingAgent._resolve_verdict(semantic, adjudication, result),
            "legitimate",
        )
        result["signals"] = [{"code": "authentication_failure"}]
        self.assertEqual(
            OllamaPhishingAgent._resolve_verdict(semantic, adjudication, result),
            "phishing",
        )


if __name__ == "__main__":
    unittest.main()
