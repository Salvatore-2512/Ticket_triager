const state = {
  data: null,
  selectedId: null,
  raw: {
    classification: null,
    reply: null,
  },
};

const els = {};

function bindElements() {
  [
    "run-status",
    "run-button",
    "validate-button",
    "tickets-input",
    "schema-input",
    "out-input",
    "feedback-input",
    "threshold-input",
    "search-input",
    "route-filter",
    "category-filter",
    "ticket-rows",
    "empty-detail",
    "ticket-detail",
    "detail-title",
    "detail-badges",
    "copy-reply-button",
    "detail-message",
    "detail-char-count",
    "detail-word-count",
    "detail-category",
    "detail-urgency",
    "detail-expected",
    "detail-route",
    "detail-route-reason",
    "detail-response",
    "correct-category",
    "correct-urgency",
    "feedback-note",
    "feedback-form",
    "save-feedback-button",
    "raw-classification",
    "raw-reply",
    "llm-calls",
    "metric-total",
    "metric-category",
    "metric-urgency",
    "metric-review",
    "metric-failures",
    "metric-feedback",
  ].forEach((id) => {
    els[id] = document.getElementById(id);
  });
}

function setStatus(message) {
  els["run-status"].textContent = message;
}

function apiConfig() {
  return {
    tickets: els["tickets-input"].value.trim(),
    schema: els["schema-input"].value.trim(),
    out: els["out-input"].value.trim(),
    feedback: els["feedback-input"].value.trim(),
    confidence_threshold: Number(els["threshold-input"].value),
  };
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const payload = await response.json();
  if (!payload.ok) {
    throw new Error(payload.error || "Request failed");
  }
  return payload.data;
}

async function loadState() {
  setStatus("Loading artifacts");
  const data = await requestJson("/api/state");
  state.data = data;
  if (!state.selectedId && data.tickets.length > 0) {
    state.selectedId = data.tickets[0].ticket_id;
  }
  hydrateConfig(data.config);
  hydrateSelects();
  renderAll();
  setStatus(statusText(data));
}

function statusText(data) {
  if (data.missing_artifacts && data.missing_artifacts.length) {
    return `Missing ${data.missing_artifacts.length} artifact file(s)`;
  }
  return `Loaded ${data.tickets.length} ticket(s) from ${data.config.out}`;
}

function hydrateConfig(config) {
  els["tickets-input"].value = config.tickets || "";
  els["schema-input"].value = config.schema || "";
  els["out-input"].value = config.out || "";
  els["feedback-input"].value = config.feedback || "";
  els["threshold-input"].value = config.confidence_threshold ?? 0.65;
}

function hydrateSelects() {
  const categories = state.data.schema.categories || [];
  const urgency = state.data.schema.urgency_levels || [];

  fillOptions(els["category-filter"], [{ value: "", label: "All categories" }].concat(
    categories.map((item) => ({ value: item, label: labelize(item) }))
  ));
  fillOptions(els["correct-category"], [{ value: "", label: "Category unchanged" }].concat(
    categories.map((item) => ({ value: item, label: labelize(item) }))
  ));
  fillOptions(els["correct-urgency"], [{ value: "", label: "Urgency unchanged" }].concat(
    urgency.map((item) => ({ value: item, label: labelize(item) }))
  ));
}

function fillOptions(select, options) {
  const current = select.value;
  select.innerHTML = "";
  options.forEach((option) => {
    const node = document.createElement("option");
    node.value = option.value;
    node.textContent = option.label;
    select.appendChild(node);
  });
  if (options.some((option) => option.value === current)) {
    select.value = current;
  }
}

function labelize(value) {
  if (value === null || value === undefined || value === "") return "N/A";
  return String(value).replaceAll("_", " ");
}

function pct(value) {
  if (typeof value !== "number") return "N/A";
  return `${Math.round(value * 100)}%`;
}

function buildMap(list) {
  const map = new Map();
  (list || []).forEach((item) => map.set(item.ticket_id, item));
  return map;
}

function combinedTickets() {
  const data = state.data;
  const pre = buildMap(data.preprocessed);
  const routes = buildMap(data.routing_decisions);
  const results = buildMap(data.triage_results);
  const comparisons = buildMap(data.prediction_comparison);
  const predictions = buildMap(data.parsed_predictions);
  return data.tickets.map((ticket) => ({
    ...ticket,
    preprocessed: pre.get(ticket.ticket_id) || {},
    route: routes.get(ticket.ticket_id) || {},
    result: results.get(ticket.ticket_id) || {},
    comparison: comparisons.get(ticket.ticket_id) || {},
    prediction: predictions.get(ticket.ticket_id) || {},
  }));
}

function renderAll() {
  renderMetrics();
  renderRows();
  renderDetail();
  renderCalls();
}

function renderMetrics() {
  const report = state.data.evaluation_report || {};
  const feedback = state.data.feedback_summary || {};
  els["metric-total"].textContent = report.total_tickets ?? state.data.tickets.length;
  els["metric-category"].textContent = pct(report.category_accuracy);
  els["metric-urgency"].textContent = pct(report.urgency_accuracy);
  els["metric-review"].textContent = report.human_review_count ?? 0;
  els["metric-failures"].textContent = report.parse_validation_failure_count ?? 0;
  els["metric-feedback"].textContent = feedback.classification_adjustments ?? 0;
}

function filteredTickets() {
  const query = els["search-input"].value.trim().toLowerCase();
  const route = els["route-filter"].value;
  const category = els["category-filter"].value;
  return combinedTickets().filter((ticket) => {
    const result = ticket.result;
    const haystack = `${ticket.ticket_id} ${ticket.customer_message} ${result.predicted_category || ""}`.toLowerCase();
    if (query && !haystack.includes(query)) return false;
    if (route && result.route !== route) return false;
    if (category && result.predicted_category !== category) return false;
    return true;
  });
}

function renderRows() {
  const rows = filteredTickets();
  els["ticket-rows"].innerHTML = "";
  rows.forEach((ticket) => {
    const result = ticket.result;
    const tr = document.createElement("tr");
    tr.dataset.selected = ticket.ticket_id === state.selectedId ? "true" : "false";
    tr.innerHTML = `
      <td title="${escapeHtml(ticket.customer_message)}">${escapeHtml(ticket.ticket_id)}</td>
      <td>${badge(result.route || "pending")}</td>
      <td>${escapeHtml(labelize(result.predicted_category))}</td>
      <td>${badge(result.predicted_urgency || "N/A")}</td>
      <td>${typeof result.confidence === "number" ? result.confidence.toFixed(2) : "N/A"}</td>
    `;
    tr.addEventListener("click", () => selectTicket(ticket.ticket_id));
    els["ticket-rows"].appendChild(tr);
  });
}

async function selectTicket(ticketId) {
  state.selectedId = ticketId;
  state.raw.classification = null;
  state.raw.reply = null;
  renderRows();
  renderDetail();
  await loadRawArtifacts(ticketId);
  renderRaw();
}

async function loadRawArtifacts(ticketId) {
  try {
    const classification = await requestJson(`/api/raw?stage=classification&ticket_id=${encodeURIComponent(ticketId)}`);
    state.raw.classification = classification.artifact;
  } catch {
    state.raw.classification = null;
  }
  try {
    const reply = await requestJson(`/api/raw?stage=reply_generation&ticket_id=${encodeURIComponent(ticketId)}`);
    state.raw.reply = reply.artifact;
  } catch {
    state.raw.reply = null;
  }
}

function selectedTicket() {
  return combinedTickets().find((ticket) => ticket.ticket_id === state.selectedId) || null;
}

function renderDetail() {
  const ticket = selectedTicket();
  if (!ticket) {
    els["empty-detail"].classList.remove("hidden");
    els["ticket-detail"].classList.add("hidden");
    return;
  }

  els["empty-detail"].classList.add("hidden");
  els["ticket-detail"].classList.remove("hidden");

  const result = ticket.result;
  const route = ticket.route;
  const comparison = ticket.comparison;
  const preprocessed = ticket.preprocessed;
  const prediction = ticket.prediction;
  const response = result.customer_reply || result.internal_note || "No reply or note generated";

  els["detail-title"].textContent = ticket.ticket_id;
  els["detail-badges"].innerHTML = [
    result.route,
    result.predicted_category,
    result.predicted_urgency,
    comparison.category_match === false || comparison.urgency_match === false ? "mismatch" : "match",
    prediction.feedback_applied ? "feedback applied" : null,
  ].filter(Boolean).map((item) => badge(item)).join("");

  els["detail-message"].textContent = ticket.customer_message;
  els["detail-char-count"].textContent = preprocessed.char_count ?? "N/A";
  els["detail-word-count"].textContent = preprocessed.word_count ?? "N/A";
  els["detail-category"].textContent = labelize(result.predicted_category);
  els["detail-urgency"].textContent = labelize(result.predicted_urgency);
  els["detail-expected"].textContent = `${labelize(ticket.expected_category)} / ${labelize(ticket.expected_urgency)}`;
  els["detail-route"].innerHTML = badge(result.route || "pending");
  els["detail-route-reason"].textContent = route.routing_reason || "N/A";
  els["detail-response"].textContent = response;
  els["feedback-note"].value = "";
  els["correct-category"].value = "";
  els["correct-urgency"].value = "";
  renderRaw();
}

function renderRaw() {
  els["raw-classification"].textContent = state.raw.classification
    ? JSON.stringify(state.raw.classification, null, 2)
    : "No classification artifact";
  els["raw-reply"].textContent = state.raw.reply
    ? JSON.stringify(state.raw.reply, null, 2)
    : "No reply artifact";
}

function renderCalls() {
  const calls = (state.data.llm_calls || []).slice(-12).reverse();
  els["llm-calls"].innerHTML = "";
  if (!calls.length) {
    els["llm-calls"].textContent = "No calls logged";
    return;
  }
  calls.forEach((call) => {
    const item = document.createElement("div");
    item.className = "call-item";
    item.innerHTML = `
      <strong>${escapeHtml(call.stage)} / ${escapeHtml(call.ticket_id)}</strong>
      <span>${escapeHtml(call.provider)} ${escapeHtml(call.model)}</span>
      <span title="${escapeHtml(call.output_artifact)}">${escapeHtml(call.output_artifact)}</span>
    `;
    els["llm-calls"].appendChild(item);
  });
}

function badge(value) {
  const text = labelize(value);
  const className = String(value || "").replaceAll("_", "-").replaceAll(" ", "-");
  return `<span class="badge ${escapeHtml(String(value || ""))} ${escapeHtml(className)}">${escapeHtml(text)}</span>`;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function runPipeline() {
  els["run-button"].disabled = true;
  setStatus("Running pipeline");
  try {
    const data = await requestJson("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(apiConfig()),
    });
    state.data = data;
    if (!selectedTicket() && data.tickets.length > 0) {
      state.selectedId = data.tickets[0].ticket_id;
    }
    hydrateConfig(data.config);
    hydrateSelects();
    renderAll();
    if (state.selectedId) await loadRawArtifacts(state.selectedId);
    renderRaw();
    setStatus(statusText(data));
  } catch (error) {
    setStatus(error.message);
  } finally {
    els["run-button"].disabled = false;
  }
}

async function validateArtifacts() {
  els["validate-button"].disabled = true;
  setStatus("Validating artifacts");
  try {
    const result = await requestJson("/api/validate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(apiConfig()),
    });
    setStatus(result.passed ? result.stdout : result.stderr || result.stdout);
  } catch (error) {
    setStatus(error.message);
  } finally {
    els["validate-button"].disabled = false;
  }
}

async function saveFeedback(event) {
  event.preventDefault();
  const ticket = selectedTicket();
  if (!ticket) return;
  const body = {
    ...apiConfig(),
    ticket_id: ticket.ticket_id,
    customer_message: ticket.customer_message,
    correct_category: els["correct-category"].value || null,
    correct_urgency: els["correct-urgency"].value || null,
    user_response: els["feedback-note"].value.trim() || null,
    note: els["feedback-note"].value.trim() || null,
  };
  if (!body.correct_category && !body.correct_urgency) {
    setStatus("Choose a corrected label");
    return;
  }
  els["save-feedback-button"].disabled = true;
  setStatus(`Saving feedback for ${ticket.ticket_id}`);
  try {
    await requestJson("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    setStatus(`Applying feedback for ${ticket.ticket_id}`);
    const data = await requestJson("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(apiConfig()),
    });
    state.data = data;
    els["feedback-note"].value = "";
    hydrateConfig(data.config);
    hydrateSelects();
    renderAll();
    await loadRawArtifacts(ticket.ticket_id);
    renderRaw();
    setStatus(`Feedback saved and applied for ${ticket.ticket_id}`);
  } catch (error) {
    setStatus(error.message);
  } finally {
    els["save-feedback-button"].disabled = false;
  }
}

async function copyReply() {
  const ticket = selectedTicket();
  if (!ticket) return;
  const text = ticket.result.customer_reply || ticket.result.internal_note || "";
  if (!text) return;
  await navigator.clipboard.writeText(text);
  setStatus(`Copied text for ${ticket.ticket_id}`);
}

function wireEvents() {
  els["run-button"].addEventListener("click", runPipeline);
  els["validate-button"].addEventListener("click", validateArtifacts);
  els["search-input"].addEventListener("input", renderRows);
  els["route-filter"].addEventListener("change", renderRows);
  els["category-filter"].addEventListener("change", renderRows);
  els["feedback-form"].addEventListener("submit", saveFeedback);
  els["copy-reply-button"].addEventListener("click", copyReply);
}

async function boot() {
  bindElements();
  wireEvents();
  try {
    await loadState();
    if (state.selectedId) {
      await loadRawArtifacts(state.selectedId);
      renderRaw();
    }
  } catch (error) {
    setStatus(error.message);
  }
}

boot();
