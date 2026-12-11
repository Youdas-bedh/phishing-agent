"""Local phishing analysis agent backed by the trained cuML model."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import cudf
import cupy as cp
import joblib


SIGNAL_PATTERNS = (
    {
        "code": "urgency",
        "title": "Urgence ou pression",
        "description": "Le message cherche à provoquer une action rapide.",
        "severity": "medium",
        "pattern": r"\b(urgent|immediat(?:e|ement)?|immediate(?:ly)?|act now|action required|derniere chance|expire[sd]?|within \d+ hours?)\b",
    },
    {
        "code": "credentials",
        "title": "Demande d'identifiants",
        "description": "Le texte fait référence à des mots de passe ou à une vérification de compte.",
        "severity": "high",
        "pattern": r"\b(password|mot de passe|identifiants?|credentials?|verify (?:your )?account|verifi(?:er|ez) (?:votre )?compte|login|connexion)\b",
    },
    {
        "code": "financial",
        "title": "Demande financière",
        "description": "Le message contient une demande ou une promesse liée à de l'argent.",
        "severity": "high",
        "pattern": r"\b(payment|paiement|invoice|facture|bank|banque|wire transfer|virement|refund|remboursement|crypto|bitcoin|gift card|carte cadeau)\b",
    },
    {
        "code": "threat",
        "title": "Menace sur le compte",
        "description": "Le message évoque un blocage, une suspension ou une sanction.",
        "severity": "high",
        "pattern": r"\b(suspend(?:ed|u|ue)?|blocked|bloque|desactiv(?:e|er)|disabled|closed|ferme|unauthorized|non autorise)\b",
    },
    {
        "code": "reward",
        "title": "Promesse inhabituelle",
        "description": "Le message annonce un gain, un cadeau ou une récompense.",
        "severity": "medium",
        "pattern": r"\b(winner|gagnant|prize|prix|lottery|loterie|reward|recompense|free gift|cadeau gratuit)\b",
    },
)

URL_PATTERN = re.compile(r"https?://[^\s<>()]+|www\.[^\s<>()]+", re.IGNORECASE)
IP_URL_PATTERN = re.compile(r"https?://(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:/|\b)", re.IGNORECASE)
SHORTENER_PATTERN = re.compile(
    r"https?://(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|ow\.ly|is\.gd|cutt\.ly)/",
    re.IGNORECASE,
)
AUTH_RESULT_PATTERN = re.compile(
    r"\b(spf|dkim|dmarc)=(pass|fail|softfail|neutral|none|temperror|permerror)\b",
    re.IGNORECASE,
)
EXPLANATION_STOPWORDS = {
    "a", "ai", "au", "aux", "avec", "ce", "ces", "ci", "com", "comme",
    "dans", "de", "des", "du", "elle", "en", "et", "gmail", "il", "je",
    "la", "le", "les", "leur", "mais", "ne", "nous", "ou", "par", "pas",
    "pour", "que", "qui", "si", "sur", "tous", "un", "une", "vos", "votre",
    "vous", "your", "the", "to",
}
CONFIRMED_TECHNICAL_SIGNAL_CODES = {"ip_link", "punycode", "authentication_failure"}
REVIEW_TECHNICAL_SIGNAL_CODES = CONFIRMED_TECHNICAL_SIGNAL_CODES | {"shortened_link"}


class PhishingAnalysisAgent:
    """Run local model inference and assemble an explainable assessment."""

    def __init__(
        self,
        model_path: Path,
        *,
        review_threshold: float = 0.50,
        phishing_threshold: float = 0.90,
        trusted_auth_servers: tuple[str, ...] = ("mx.google.com",),
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Model bundle not found: {model_path}")

        bundle = joblib.load(model_path)
        required_keys = {"vectorizer", "classifier", "threshold", "metadata"}
        missing_keys = required_keys.difference(bundle)
        if missing_keys:
            raise ValueError(f"Invalid model bundle, missing keys: {sorted(missing_keys)}")

        self.vectorizer = bundle["vectorizer"]
        self.classifier = bundle["classifier"]
        if not 0 < review_threshold < phishing_threshold < 1:
            raise ValueError("Expected 0 < review_threshold < phishing_threshold < 1.")
        self.training_threshold = float(bundle["threshold"])
        self.review_threshold = review_threshold
        self.phishing_threshold = phishing_threshold
        self.trusted_auth_servers = {
            server.strip().casefold().rstrip(".")
            for server in trusted_auth_servers
            if server.strip()
        }
        self.metadata = bundle["metadata"]
        self.feature_names = self.vectorizer.get_feature_names()
        self.coefficients = cp.asarray(self.classifier.coef_).reshape(-1)
        self._inference_lock = threading.Lock()

    def analyze(
        self,
        *,
        sender: str,
        recipient: str,
        subject: str,
        body: str,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        started_at = time.perf_counter()
        combined_text = self._combine_email(sender, recipient, subject, body)
        ignored_tokens = self._address_tokens(sender, recipient)

        with self._inference_lock:
            features = self.vectorizer.transform(cudf.Series([combined_text]))
            probabilities = cp.asarray(self.classifier.predict_proba(features))
            phishing_probability = float(probabilities[0, 1].item())
            evidence = self._extract_evidence(features, ignored_tokens)

        signals = self._detect_signals(combined_text)
        authentication = self._authentication(headers or {})
        failure_statuses = {"fail", "softfail", "permerror"}
        authentication_failed = authentication["dmarc"] in failure_statuses or (
            authentication["spf"] in failure_statuses
            and authentication["dkim"] in failure_statuses
        )
        if authentication_failed:
            signals.append(
                {
                    "code": "authentication_failure",
                    "title": "Échec d'authentification",
                    "description": "Un contrôle SPF, DKIM ou DMARC signale un échec.",
                    "severity": "high",
                    "matches": [
                        f"{protocol.upper()}={authentication[protocol]}"
                        for protocol in ("spf", "dkim", "dmarc")
                        if authentication[protocol] in {"fail", "softfail", "permerror"}
                    ],
                }
            )
        verdict = self._verdict(phishing_probability, signals, authentication)
        return {
            "analysis_id": str(uuid4()),
            "verdict": verdict,
            "baseline_verdict": verdict,
            "decision_source": "baseline_policy",
            "risk_level": self._risk_level(verdict, phishing_probability),
            "phishing_probability": phishing_probability,
            "decision_threshold": self.review_threshold,
            "phishing_threshold": self.phishing_threshold,
            "score_is_calibrated": False,
            "authentication": authentication,
            "signals": signals,
            "evidence": evidence,
            "recommendations": self._recommendations(verdict, signals),
            "model": {
                "name": self.metadata.get("model_type", "cuML phishing baseline"),
                "created_at_utc": self.metadata.get("created_at_utc"),
            },
            "latency_ms": round((time.perf_counter() - started_at) * 1_000, 2),
        }

    def apply_agent_verdict(self, result: dict[str, Any], verdict: str) -> None:
        if verdict not in {"legitimate", "suspicious", "phishing"}:
            raise ValueError(f"Unsupported agent verdict: {verdict}")
        result["baseline_verdict"] = result.get("baseline_verdict", result["verdict"])
        result["verdict"] = verdict
        result["decision_source"] = "ollama_agent"
        result["risk_level"] = self._risk_level(verdict, result["phishing_probability"])
        result["recommendations"] = self._recommendations(verdict, result["signals"])

    @staticmethod
    def _combine_email(sender: str, recipient: str, subject: str, body: str) -> str:
        # Addresses are handled as metadata; using them as words creates dataset leakage.
        return " ".join(part.strip() for part in (subject, body) if part.strip())

    @staticmethod
    def _address_tokens(sender: str, recipient: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", f"{sender} {recipient}".casefold()))

    def _extract_evidence(
        self,
        features: Any,
        ignored_tokens: set[str],
        limit_per_direction: int = 5,
    ) -> list[dict[str, Any]]:
        if features.nnz == 0:
            return []

        feature_indices = features.indices
        contributions = features.data * self.coefficients[feature_indices]
        evidence: list[dict[str, Any]] = []

        for direction, mask in (
            ("risk", contributions > 0),
            ("legitimate", contributions < 0),
        ):
            positions = cp.where(mask)[0]
            if positions.size == 0:
                continue

            direction_values = cp.abs(contributions[positions])
            candidate_count = min(50, int(positions.size))
            top_positions = positions[cp.argsort(direction_values)[-candidate_count:][::-1]]
            vocabulary_indices = cp.asnumpy(feature_indices[top_positions]).tolist()
            values = cp.asnumpy(contributions[top_positions]).tolist()
            terms = self.feature_names.iloc[vocabulary_indices].to_pandas().tolist()

            accepted = 0
            for term, value in zip(terms, values, strict=True):
                tokens = set(re.findall(r"[a-z0-9]+", str(term).casefold()))
                if (
                    not tokens
                    or all(len(token) < 3 for token in tokens)
                    or tokens.issubset(EXPLANATION_STOPWORDS)
                    or tokens & ignored_tokens
                ):
                    continue
                evidence.append({
                    "term": str(term),
                    "direction": direction,
                    "contribution": round(float(value), 6),
                })
                accepted += 1
                if accepted == limit_per_direction:
                    break

        return evidence

    @staticmethod
    def _detect_signals(text: str) -> list[dict[str, Any]]:
        signals: list[dict[str, Any]] = []
        lowered_text = text.casefold()

        for definition in SIGNAL_PATTERNS:
            matches = sorted(
                {match.group(0) for match in re.finditer(definition["pattern"], lowered_text)}
            )
            if matches:
                signals.append(
                    {
                        "code": definition["code"],
                        "title": definition["title"],
                        "description": definition["description"],
                        "severity": definition["severity"],
                        "matches": matches[:5],
                    }
                )

        urls = URL_PATTERN.findall(text)
        if urls:
            signals.append(
                {
                    "code": "links",
                    "title": "Liens externes",
                    "description": f"Le message contient {len(urls)} lien(s) à vérifier avant ouverture.",
                    "severity": "medium",
                    "matches": urls[:5],
                }
            )
        if IP_URL_PATTERN.search(text):
            signals.append(
                {
                    "code": "ip_link",
                    "title": "Adresse IP dans un lien",
                    "description": "Un lien utilise une adresse IP directe au lieu d'un domaine identifiable.",
                    "severity": "high",
                    "matches": IP_URL_PATTERN.findall(text)[:5],
                }
            )
        if SHORTENER_PATTERN.search(text):
            signals.append(
                {
                    "code": "shortened_link",
                    "title": "Lien raccourci",
                    "description": "La destination réelle du lien est masquée par un raccourcisseur.",
                    "severity": "high",
                    "matches": SHORTENER_PATTERN.findall(text)[:5],
                }
            )
        if "xn--" in lowered_text:
            signals.append(
                {
                    "code": "punycode",
                    "title": "Domaine encode",
                    "description": "Le message contient un domaine Punycode pouvant imiter un nom connu.",
                    "severity": "high",
                    "matches": ["xn--"],
                }
            )

        return signals

    def _authentication(self, headers: dict[str, str]) -> dict[str, str]:
        results = {"spf": "unknown", "dkim": "unknown", "dmarc": "unknown"}
        for name, raw_value in headers.items():
            if name.casefold() not in {"authentication-results", "arc-authentication-results"}:
                continue
            for value in raw_value.splitlines():
                sections = [section.strip() for section in value.split(";")]
                if sections and sections[0].casefold().startswith("i="):
                    sections = sections[1:]
                if not sections:
                    continue
                auth_server = sections[0].casefold().rstrip(".")
                if auth_server not in self.trusted_auth_servers:
                    continue
                for protocol, status in AUTH_RESULT_PATTERN.findall(";".join(sections[1:])):
                    key = protocol.casefold()
                    if results[key] == "unknown":
                        results[key] = status.casefold()
        return results

    def _verdict(
        self,
        probability: float,
        signals: list[dict[str, Any]],
        authentication: dict[str, str],
    ) -> str:
        signal_codes = {signal["code"] for signal in signals}
        has_confirmed_technical_signal = bool(
            signal_codes & CONFIRMED_TECHNICAL_SIGNAL_CODES
        )
        has_review_technical_signal = bool(signal_codes & REVIEW_TECHNICAL_SIGNAL_CODES)
        authentication_verified = authentication["dmarc"] == "pass" and (
            authentication["spf"] == "pass" or authentication["dkim"] == "pass"
        )

        if probability >= self.phishing_threshold:
            return "phishing"
        if has_confirmed_technical_signal and probability >= self.review_threshold:
            return "phishing"
        if authentication_verified and not has_review_technical_signal:
            return "legitimate"
        if probability >= self.review_threshold or has_review_technical_signal:
            return "suspicious"
        return "legitimate"

    def _risk_level(self, verdict: str, probability: float) -> str:
        if verdict == "phishing" and probability >= 0.95:
            return "critical"
        if verdict == "phishing":
            return "high"
        if verdict == "suspicious":
            return "elevated"
        return "low"

    @staticmethod
    def _recommendations(verdict: str, signals: list[dict[str, Any]]) -> list[str]:
        if verdict == "phishing":
            recommendations = [
                "N'ouvrez aucun lien et ne téléchargez aucune pièce jointe.",
                "Vérifiez la demande par un canal officiel indépendant de cet email.",
                "Signalez le message à l'équipe sécurité ou à votre fournisseur de messagerie.",
            ]
            if any(signal["code"] == "credentials" for signal in signals):
                recommendations.append(
                    "Si des identifiants ont déjà été saisis, changez immédiatement le mot de passe concerné."
                )
            return recommendations

        if verdict == "suspicious":
            return [
                "Vérifiez l'expéditeur par un canal officiel avant d'agir.",
                "Pour une décision plus fiable, analysez le fichier .eml avec ses résultats SPF, DKIM et DMARC.",
                "N'envoyez aucune information sensible tant que l'authenticité n'est pas confirmée.",
            ]

        return [
            "Aucun risque élevé n'a été détecté par la baseline locale.",
            "Vérifiez tout de même l'adresse de l'expéditeur et la destination des liens inattendus.",
        ]
