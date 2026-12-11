const form = document.querySelector("#analysis-form");
const analyzeButton = document.querySelector("#analyze-button");
const bodyInput = document.querySelector("#body");
const emptyState = document.querySelector("#empty-state");
const resultView = document.querySelector("#result-view");
const errorState = document.querySelector("#error-state");
const mailboxSyncButton = document.querySelector("#sync-mailbox");
const historyKey = "phishing-agent-history-v1";

const exampleEmail = {
  sender: "security@account-verification.example",
  recipient: "alex@example.com",
  subject: "URGENT - votre compte sera suspendu",
  body: "Une activite non autorisee a ete detectee. Verifiez immediatement votre compte et votre mot de passe sur http://198.51.100.10/login pour eviter sa suspension.",
};

function setText(selector, value) {
  document.querySelector(selector).textContent = value;
}

function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function verdictLabel(verdict) {
  if (verdict === "phishing") return "Phishing";
  if (verdict === "suspicious") return "À vérifier";
  return "Légitime";
}

function setLoading(isLoading) {
  analyzeButton.disabled = isLoading;
  analyzeButton.classList.toggle("loading", isLoading);
  analyzeButton.querySelector(".button-label").textContent = isLoading
    ? "Analyse en cours"
    : "Analyser l'email";
  document.querySelector(".analysis-panel").setAttribute("aria-busy", String(isLoading));
}

function showError(message) {
  emptyState.hidden = true;
  resultView.hidden = true;
  errorState.hidden = false;
  setText("#error-message", message);
}

function riskColor(level) {
  if (level === "critical" || level === "high") return "#bd353b";
  if (level === "elevated") return "#a86512";
  return "#157058";
}

function renderSignals(signals) {
  const container = document.querySelector("#signal-list");
  container.replaceChildren();
  setText("#signal-count", String(signals.length));

  if (signals.length === 0) {
    const empty = document.createElement("div");
    empty.className = "no-signals";
    empty.textContent = "Aucun motif explicite détecté par les règles locales.";
    container.append(empty);
    return;
  }

  signals.forEach((signal) => {
    const item = document.createElement("div");
    item.className = `signal-item ${signal.severity}`;
    const severity = document.createElement("span");
    severity.className = "signal-severity";
    severity.setAttribute("aria-hidden", "true");
    const content = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = signal.title;
    const description = document.createElement("span");
    const matches = signal.matches.length ? ` Indices: ${signal.matches.join(", ")}.` : "";
    description.textContent = `${signal.description}${matches}`;
    content.append(title, description);
    item.append(severity, content);
    container.append(item);
  });
}

function renderEvidence(evidence) {
  const riskContainer = document.querySelector("#risk-evidence");
  const safeContainer = document.querySelector("#safe-evidence");
  riskContainer.replaceChildren();
  safeContainer.replaceChildren();

  evidence.forEach((entry) => {
    const tag = document.createElement("span");
    tag.className = `evidence-tag ${entry.direction}`;
    tag.textContent = entry.term;
    tag.title = `Contribution: ${entry.contribution}`;
    (entry.direction === "risk" ? riskContainer : safeContainer).append(tag);
  });
}

function renderRecommendations(recommendations) {
  const list = document.querySelector("#recommendation-list");
  list.replaceChildren();
  recommendations.forEach((recommendation) => {
    const item = document.createElement("li");
    item.textContent = recommendation;
    list.append(item);
  });
}

function renderAgent(agent) {
  setText("#agent-model", agent.model);
  setText("#agent-summary", agent.summary);
  setText("#agent-action", agent.recommended_action);
  setText(
    "#agent-semantic",
    agent.semantic_verdict
      ? `Lecture sémantique : ${verdictLabel(agent.semantic_verdict)}`
      : "Lecture sémantique indisponible",
  );
  setText("#agent-tools", `Outils : ${agent.tools_used.join(", ")}`);
  setText("#agent-latency", `${(agent.latency_ms / 1000).toFixed(1)} s`);

  const status = document.querySelector("#agent-status");
  const isFallback = agent.status === "fallback";
  status.textContent = isFallback ? "Mode de secours" : "Analyse terminée";
  status.classList.toggle("fallback", isFallback);

  const reasoning = document.querySelector("#agent-reasoning");
  reasoning.replaceChildren();
  agent.reasoning.forEach((reason) => {
    const item = document.createElement("li");
    item.textContent = reason;
    reasoning.append(item);
  });
}

function renderAuthentication(authentication) {
  ["spf", "dkim", "dmarc"].forEach((protocol) => {
    const value = authentication?.[protocol] || "unknown";
    const element = document.querySelector(`#auth-${protocol}`);
    element.textContent = value === "unknown" ? "Inconnu" : value.toUpperCase();
    element.dataset.status = value;
  });
}

function renderResult(result) {
  errorState.hidden = true;
  emptyState.hidden = true;
  resultView.hidden = false;

  const isPhishing = result.verdict === "phishing";
  const isSuspicious = result.verdict === "suspicious";
  setText(
    "#verdict-title",
    isPhishing
      ? "Phishing probable"
      : isSuspicious
        ? "Authenticité à vérifier"
        : "Email probablement légitime",
  );
  setText(
    "#verdict-summary",
    isPhishing
      ? "Des indices techniques ou un score ML très élevé justifient le blocage du message."
      : isSuspicious
        ? "Le modèle hésite et aucune preuve suffisante ne permet d'affirmer qu'il s'agit d'un phishing."
        : "Les indices disponibles ne montrent pas de risque élevé.",
  );
  setText("#risk-score", formatPercent(result.phishing_probability));
  setText("#verdict-label", verdictLabel(result.verdict));
  setText("#baseline-label", verdictLabel(result.baseline_verdict));
  setText("#model-score-value", formatPercent(result.phishing_probability));
  setText("#latency-value", `${result.latency_ms.toFixed(0)} ms`);

  const gauge = document.querySelector("#risk-gauge");
  gauge.style.setProperty("--angle", `${result.phishing_probability * 360}deg`);
  gauge.style.setProperty("--gauge-color", riskColor(result.risk_level));
  gauge.setAttribute("aria-label", `Score ML non calibré ${formatPercent(result.phishing_probability)}`);

  renderAuthentication(result.authentication);
  renderSignals(result.signals);
  renderEvidence(result.evidence);
  renderRecommendations(result.recommendations);
  renderAgent(result.agent);
}

function readHistory() {
  try {
    return JSON.parse(localStorage.getItem(historyKey) || "[]");
  } catch {
    return [];
  }
}

function renderHistory() {
  const container = document.querySelector("#history-list");
  const history = readHistory();
  container.replaceChildren();

  if (history.length === 0) {
    const empty = document.createElement("div");
    empty.className = "history-empty";
    empty.textContent = "Aucune analyse dans cette session.";
    container.append(empty);
    return;
  }

  history.forEach((entry) => {
    const item = document.createElement("div");
    item.className = `history-item ${entry.verdict}`;
    const subject = document.createElement("strong");
    subject.textContent = entry.subject || "Sans objet";
    subject.title = entry.subject || "Sans objet";
    const details = document.createElement("span");
    details.textContent = `${formatPercent(entry.score)} - ${verdictLabel(entry.verdict)}`;
    const timestamp = document.createElement("span");
    timestamp.textContent = new Date(entry.createdAt).toLocaleString("fr-FR");
    item.append(subject, details, timestamp);
    container.append(item);
  });
}

function saveHistory(subject, result) {
  const history = readHistory();
  history.unshift({
    subject,
    score: result.phishing_probability,
    verdict: result.verdict,
    createdAt: new Date().toISOString(),
  });
  localStorage.setItem(historyKey, JSON.stringify(history.slice(0, 5)));
  renderHistory();
}

function mailboxStateLabel(state) {
  const labels = {
    disabled: "Non configurée",
    misconfigured: "Configuration incomplète",
    syncing: "Synchronisation",
    error: "Erreur IMAP",
    ready: "Connectée",
  };
  return labels[state] || "Indisponible";
}

function renderMailboxMessages(messages) {
  const container = document.querySelector("#mailbox-list");
  container.replaceChildren();
  if (messages.length === 0) {
    const empty = document.createElement("div");
    empty.className = "mailbox-empty";
    empty.textContent = "Aucun email analysé depuis la boîte dédiée.";
    container.append(empty);
    return;
  }

  messages.forEach((message) => {
    const item = document.createElement("button");
    item.type = "button";
    item.className = `mailbox-item ${message.verdict}`;
    item.addEventListener("click", async () => {
      try {
        const response = await fetch(`/api/mailbox/messages/${encodeURIComponent(message.analysis_id)}`);
        if (!response.ok) throw new Error("Analyse introuvable.");
        renderResult(await response.json());
        document.querySelector(".analysis-panel").scrollIntoView({ behavior: "smooth", block: "start" });
      } catch (error) {
        showError(error.message || "Impossible d'ouvrir cette analyse.");
      }
    });

    const verdict = document.createElement("span");
    verdict.className = "mailbox-verdict";
    verdict.textContent = verdictLabel(message.verdict);
    const identity = document.createElement("span");
    identity.className = "mailbox-identity";
    const subject = document.createElement("strong");
    subject.textContent = message.subject || "Sans objet";
    const sender = document.createElement("span");
    sender.textContent = message.sender || "Expéditeur inconnu";
    identity.append(subject, sender);
    const score = document.createElement("strong");
    score.className = "mailbox-score";
    score.textContent = formatPercent(message.phishing_probability);
    const date = document.createElement("time");
    date.dateTime = message.processed_at;
    date.textContent = new Date(message.processed_at).toLocaleString("fr-FR");
    item.append(verdict, identity, score, date);
    container.append(item);
  });
}

async function loadMailbox() {
  const statusElement = document.querySelector("#mailbox-status");
  try {
    const [statusResponse, messagesResponse] = await Promise.all([
      fetch("/api/mailbox/status"),
      fetch("/api/mailbox/messages?limit=50"),
    ]);
    if (!statusResponse.ok || !messagesResponse.ok) throw new Error("Boîte indisponible");
    const status = await statusResponse.json();
    const messages = await messagesResponse.json();
    statusElement.textContent = mailboxStateLabel(status.state);
    statusElement.dataset.state = status.state;
    mailboxSyncButton.disabled = !status.enabled || !status.configured || status.state === "syncing";
    setText("#mailbox-address", status.address || "Aucune boîte connectée");
    renderMailboxMessages(messages);
  } catch {
    statusElement.textContent = "Indisponible";
    statusElement.dataset.state = "error";
    mailboxSyncButton.disabled = true;
  }
}

async function analyzeEmail(event) {
  event.preventDefault();
  const data = Object.fromEntries(new FormData(form).entries());
  if (!data.body.trim()) {
    showError("Ajoutez le corps de l'email avant de lancer l'analyse.");
    return;
  }

  setLoading(true);
  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(typeof payload.detail === "string" ? payload.detail : "Le serveur a refusé l'analyse.");
    }
    renderResult(payload);
    saveHistory(data.subject, payload);
  } catch (error) {
    showError(error.message || "Impossible de joindre le service local.");
  } finally {
    setLoading(false);
  }
}

async function checkHealth() {
  const status = document.querySelector("#system-status");
  try {
    const response = await fetch("/api/health");
    if (!response.ok) throw new Error("Service indisponible");
    status.classList.add("ready");
    const health = await response.json();
    setText(
      "#status-label",
      health.ollama?.status === "ready" ? "Agent Qwen3 prêt" : "ML prêt, Ollama indisponible",
    );
  } catch {
    status.classList.add("error");
    setText("#status-label", "Modèle indisponible");
  }
}

form.addEventListener("submit", analyzeEmail);
bodyInput.addEventListener("input", () => {
  const count = bodyInput.value.length;
  setText("#character-count", `${count} caractère${count > 1 ? "s" : ""}`);
});

document.querySelector("#load-example").addEventListener("click", () => {
  Object.entries(exampleEmail).forEach(([field, value]) => {
    document.querySelector(`#${field}`).value = value;
  });
  bodyInput.dispatchEvent(new Event("input"));
  bodyInput.focus();
});

document.querySelector("#clear-form").addEventListener("click", () => {
  form.reset();
  bodyInput.dispatchEvent(new Event("input"));
  bodyInput.focus();
});

document.querySelector("#clear-history").addEventListener("click", () => {
  localStorage.removeItem(historyKey);
  renderHistory();
});

mailboxSyncButton.addEventListener("click", async () => {
  mailboxSyncButton.disabled = true;
  mailboxSyncButton.textContent = "Synchronisation";
  try {
    const response = await fetch("/api/mailbox/sync", { method: "POST" });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "Synchronisation impossible.");
  } catch (error) {
    const status = document.querySelector("#mailbox-status");
    status.textContent = error.message || "Erreur IMAP";
    status.dataset.state = "error";
  } finally {
    mailboxSyncButton.textContent = "Synchroniser";
    await loadMailbox();
  }
});

renderHistory();
checkHealth();
loadMailbox();
window.setInterval(loadMailbox, 15000);
