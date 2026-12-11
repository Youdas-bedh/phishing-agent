"""External input integrations for the local phishing platform."""

from .mailbox import MailboxCollector, MailboxConfig, MailboxStore

__all__ = ["MailboxCollector", "MailboxConfig", "MailboxStore"]
