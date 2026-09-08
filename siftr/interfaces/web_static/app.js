const statusEl = document.getElementById("status");
const failuresEl = document.getElementById("failures");
const emptyStateEl = document.getElementById("empty-state");
const queueEl = document.getElementById("queue");
const progressEl = document.getElementById("progress");
const cardContainerEl = document.getElementById("card-container");
const decidedListEl = document.getElementById("decided-list");
const prevBtn = document.getElementById("prev-btn");
const nextBtn = document.getElementById("next-btn");
const runBtn = document.getElementById("run-btn");
const executeBtn = document.getElementById("execute-btn");
const undoBtn = document.getElementById("undo-btn");
const historyBtn = document.getElementById("history-btn");
const historyPanelEl = document.getElementById("history-panel");
const historyListEl = document.getElementById("history-list");
const correctionsBtn = document.getElementById("corrections-btn");
const correctionsPanelEl = document.getElementById("corrections-panel");
const correctionsListEl = document.getElementById("corrections-list");
const showAllCheck = document.getElementById("show-all-check");
const includeRejectedCheck = document.getElementById("include-rejected-check");
const approveAllBtn = document.getElementById("approve-all-btn");
const taxonomyBtn = document.getElementById("taxonomy-btn");
const taxonomyPanelEl = document.getElementById("taxonomy-panel");
const taxonomyListEl = document.getElementById("taxonomy-list");
const taxonomyNewCategoryEl = document.getElementById("taxonomy-new-category");
const taxonomyNewHintEl = document.getElementById("taxonomy-new-hint");
const taxonomyAddBtn = document.getElementById("taxonomy-add-btn");
const rulesBtn = document.getElementById("rules-btn");
const rulesPanelEl = document.getElementById("rules-panel");
const rulesListEl = document.getElementById("rules-list");
const rulesNewPatternEl = document.getElementById("rules-new-pattern");
const rulesNewCategoryEl = document.getElementById("rules-new-category");
const rulesAddBtn = document.getElementById("rules-add-btn");

let proposals = [];
let focusedId = null; // id of the proposal shown in the detail card / keyboard shortcuts act on

function setStatus(text) {
  statusEl.textContent = text;
}

async function api(method, path, body) {
  // A custom header a cross-origin form (or no-cors fetch) can never set -
  // this is what the backend's CSRF check requires on every state-changing
  // request. See web.py's _require_client_header for why.
  const headers = { "x-siftr-client": "1" };
  if (body) headers["Content-Type"] = "application/json";

  const res = await fetch(path, {
    method,
    headers,
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.detail || `${method} ${path} failed (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return data;
}

function renderFailures(failures, directoryErrors) {
  failuresEl.innerHTML = "";
  for (const err of directoryErrors || []) {
    const div = document.createElement("div");
    div.className = "failure";
    div.textContent = `watch directory problem: ${err}`;
    failuresEl.appendChild(div);
  }
  for (const f of failures || []) {
    const div = document.createElement("div");
    div.className = "failure";
    div.textContent = `${f.name}: ${f.reason}`;
    failuresEl.appendChild(div);
  }
}

function firstUndecidedId() {
  const p = proposals.find((p) => p.approved === null);
  return p ? p.id : null;
}

function render() {
  const hasProposals = proposals.length > 0;
  emptyStateEl.style.display = hasProposals ? "none" : "block";
  queueEl.style.display = hasProposals ? "block" : "none";
  executeBtn.disabled = !hasProposals;

  if (!hasProposals) {
    decidedListEl.innerHTML = "";
    return;
  }

  renderCard();
  renderDecidedList();
}

function renderCard() {
  cardContainerEl.innerHTML = "";
  const focused = proposals.find((p) => p.id === focusedId);
  const position = proposals.findIndex((p) => p.id === focusedId) + 1;
  const decidedCount = proposals.filter((p) => p.approved !== null).length;

  if (!focused) {
    progressEl.textContent = `All ${proposals.length} reviewed - click "Execute approved" to apply your decisions.`;
    cardContainerEl.appendChild(emptyCard());
    return;
  }

  progressEl.textContent = `Proposal ${position} of ${proposals.length} (${decidedCount} decided)`;
  cardContainerEl.appendChild(renderProposalCard(focused));
}

function emptyCard() {
  const div = document.createElement("div");
  div.className = "proposal all-done";
  div.textContent = "Nothing left to review.";
  return div;
}

function renderProposalCard(p) {
  const li = document.createElement("div");
  li.className = "proposal";
  li.dataset.id = p.id;
  if (p.approved === true) li.classList.add("decided-approve");
  if (p.approved === false) li.classList.add("decided-reject");
  if (p.needs_review) li.classList.add("review-flag");

  const header = document.createElement("div");
  header.className = "proposal-header";
  const source = document.createElement("div");
  source.className = "source";
  source.textContent = p.source.split("/").pop();
  const confidence = document.createElement("div");
  confidence.className = "confidence";
  confidence.textContent = `${Math.round(p.confidence * 100)}% - ${p.category}`;
  header.appendChild(source);
  header.appendChild(confidence);
  li.appendChild(header);

  const arrow = document.createElement("div");
  arrow.className = "arrow-line";
  arrow.textContent = `-> ${p.destination}` + (p.renamed ? " (renamed)" : "");
  li.appendChild(arrow);

  const reason = document.createElement("div");
  reason.className = "reason";
  reason.textContent = p.reason;
  li.appendChild(reason);

  if (p.needs_review) {
    const note = document.createElement("div");
    note.className = "review-note";
    note.textContent = "FLAGGED FOR REVIEW: vision model detected handwriting";
    li.appendChild(note);
  }

  if (p.duplicate_note) {
    const note = document.createElement("div");
    note.className = "duplicate-note";
    note.textContent = `POSSIBLE DUPLICATE: ${p.duplicate_note}`;
    li.appendChild(note);
  }

  const actions = document.createElement("div");
  actions.className = "proposal-actions";

  const openFileBtn = document.createElement("button");
  openFileBtn.className = "small secondary";
  openFileBtn.textContent = "Open file (O)";
  openFileBtn.onclick = () => openFile(p.id);

  const approveBtn = document.createElement("button");
  approveBtn.className = "small";
  approveBtn.textContent = "Approve (Y)";
  approveBtn.onclick = () => decide(p.id, "approve");

  const rejectBtn = document.createElement("button");
  rejectBtn.className = "small secondary";
  rejectBtn.textContent = "Reject (N)";
  rejectBtn.onclick = () => decide(p.id, "reject");

  const editBtn = document.createElement("button");
  editBtn.className = "small secondary";
  editBtn.textContent = "Edit (E)";
  editBtn.onclick = () => openEdit(p.id);

  actions.appendChild(openFileBtn);
  actions.appendChild(approveBtn);
  actions.appendChild(rejectBtn);
  actions.appendChild(editBtn);
  li.appendChild(actions);

  const editRow = document.createElement("div");
  editRow.className = "edit-row";
  const input = document.createElement("input");
  input.type = "text";
  input.value = p.destination;
  input.onkeydown = (ev) => {
    if (ev.key === "Enter") { ev.preventDefault(); decide(p.id, "edit", input.value); }
    if (ev.key === "Escape") { ev.preventDefault(); editRow.classList.remove("open"); input.blur(); }
  };
  const saveBtn = document.createElement("button");
  saveBtn.className = "small";
  saveBtn.textContent = "Save";
  saveBtn.onclick = () => decide(p.id, "edit", input.value);
  editRow.appendChild(input);
  editRow.appendChild(saveBtn);
  li.appendChild(editRow);

  return li;
}

function renderDecidedList() {
  decidedListEl.innerHTML = "";
  const decided = proposals.filter((p) => p.approved !== null);
  for (const p of decided) {
    const li = document.createElement("li");
    li.className = "decided-row";
    if (p.id === focusedId) li.classList.add("focused");

    const badge = document.createElement("span");
    badge.className = "decided-badge " + (p.approved ? "badge-approve" : "badge-reject");
    badge.textContent = p.approved ? "approved" : "rejected";

    const name = document.createElement("span");
    name.className = "decided-name";
    name.textContent = p.source.split("/").pop();

    const revisit = document.createElement("button");
    revisit.className = "small secondary";
    revisit.textContent = "Revisit";
    revisit.onclick = () => { focusedId = p.id; render(); };

    li.appendChild(badge);
    li.appendChild(name);
    li.appendChild(revisit);
    decidedListEl.appendChild(li);
  }
}

function openFile(id) {
  // Opens the real file in a new tab, served straight from disk by the
  // backend - the browser renders it natively (PDF/image/text) or offers a
  // download for anything else, so you can actually look at the content
  // before deciding instead of trusting the filename and reason alone.
  window.open(`/api/proposals/${id}/file`, "_blank");
}

function openEdit(id) {
  const card = cardContainerEl.querySelector(`[data-id="${id}"]`);
  if (!card) return;
  const row = card.querySelector(".edit-row");
  row.classList.add("open");
  row.querySelector("input").focus();
}

function flash(id, kind) {
  const card = cardContainerEl.querySelector(`[data-id="${id}"]`);
  if (!card) return;
  card.classList.add(kind === "approve" ? "flash-approve" : "flash-reject");
  setTimeout(() => card.classList.remove("flash-approve", "flash-reject"), 350);
}

async function decide(id, action, destination) {
  try {
    const updated = await api("POST", `/api/proposals/${id}`, { action, destination });
    const idx = proposals.findIndex((p) => p.id === id);
    if (idx !== -1) proposals[idx] = updated;

    if (action === "approve" || action === "reject") {
      flash(id, action);
      // auto-advance to the next undecided proposal, same rhythm as pressing
      // y/n repeatedly in the CLI's review loop
      focusedId = firstUndecidedId();
    }
    render();
  } catch (err) {
    setStatus(err.message);
  }
}

function moveFocus(direction) {
  if (proposals.length === 0) return;
  const currentIndex = proposals.findIndex((p) => p.id === focusedId);
  let nextIndex;
  if (currentIndex === -1) {
    nextIndex = direction > 0 ? 0 : proposals.length - 1;
  } else {
    nextIndex = (currentIndex + direction + proposals.length) % proposals.length;
  }
  focusedId = proposals[nextIndex].id;
  render();
}

prevBtn.onclick = () => moveFocus(-1);
nextBtn.onclick = () => moveFocus(1);

document.addEventListener("keydown", (ev) => {
  const typing = document.activeElement && document.activeElement.tagName === "INPUT";
  if (typing) return; // the input's own onkeydown handles Enter/Escape

  if (proposals.length === 0) return;

  if (ev.key === "y" || ev.key === "Y") {
    if (focusedId !== null) decide(focusedId, "approve");
  } else if (ev.key === "n" || ev.key === "N") {
    if (focusedId !== null) decide(focusedId, "reject");
  } else if (ev.key === "e" || ev.key === "E") {
    if (focusedId !== null) openEdit(focusedId);
  } else if (ev.key === "o" || ev.key === "O") {
    if (focusedId !== null) openFile(focusedId);
  } else if (ev.key === "ArrowDown" || ev.key === "j") {
    ev.preventDefault();
    moveFocus(1);
  } else if (ev.key === "ArrowUp" || ev.key === "k") {
    ev.preventDefault();
    moveFocus(-1);
  }
});

async function runScan(force) {
  return api("POST", "/api/run", {
    force: !!force,
    show_all: showAllCheck.checked,
    include_rejected: includeRejectedCheck.checked,
  });
}

runBtn.onclick = async () => {
  setStatus("scanning and classifying...");
  runBtn.disabled = true;
  try {
    let data;
    try {
      data = await runScan(false);
    } catch (err) {
      if (err.status !== 409) throw err;
      // a previous plan's decisions are still pending - never discard them
      // without asking first
      if (!confirm(`${err.message}\n\nRescan and discard them?`)) {
        setStatus("scan cancelled - your existing proposals are untouched.");
        return;
      }
      data = await runScan(true);
    }
    proposals = data.proposals;
    focusedId = firstUndecidedId();
    renderFailures(data.failures, data.directory_errors);
    render();
    const skippedNote = data.skipped_rejected
      ? ` (${data.skipped_rejected} previously-rejected file(s) skipped)`
      : "";
    setStatus((proposals.length ? "" : "nothing to organize.") + skippedNote);
  } catch (err) {
    setStatus(err.message);
  } finally {
    runBtn.disabled = false;
  }
};

executeBtn.onclick = async () => {
  setStatus("executing approved moves...");
  try {
    const data = await api("POST", "/api/execute");
    const moved = data.results.reduce((sum, r) => sum + r.moved, 0);
    const failed = data.results.reduce((sum, r) => sum + r.failures.length, 0);
    setStatus(`moved ${moved} file(s).` + (failed ? ` ${failed} failed - see console.` : ""));
    if (failed) console.warn(data.results);
    proposals = [];
    focusedId = null;
    renderFailures([]);
    render();
  } catch (err) {
    setStatus(err.message);
  }
};

undoBtn.onclick = async () => {
  setStatus("undoing last run...");
  try {
    await api("POST", "/api/undo", {});
    setStatus("undone.");
    if (!historyPanelEl.hidden) await loadHistory(); // keep an open panel's statuses in sync
  } catch (err) {
    setStatus(err.message);
  }
};

historyBtn.onclick = async () => {
  if (!historyPanelEl.hidden) {
    historyPanelEl.hidden = true;
    return;
  }
  historyPanelEl.hidden = false;
  await loadHistory();
};

correctionsBtn.onclick = async () => {
  if (!correctionsPanelEl.hidden) {
    correctionsPanelEl.hidden = true;
    return;
  }
  correctionsPanelEl.hidden = false;
  try {
    const corrections = await api("GET", "/api/corrections");
    renderCorrections(corrections);
  } catch (err) {
    setStatus(err.message);
  }
};

function renderCorrections(corrections) {
  correctionsListEl.innerHTML = "";
  if (!corrections.length) {
    const li = document.createElement("li");
    li.className = "history-empty";
    li.textContent = "no corrections recorded yet.";
    correctionsListEl.appendChild(li);
    return;
  }
  for (const c of corrections) {
    const li = document.createElement("li");
    li.className = "history-row";
    const info = document.createElement("div");
    info.className = "history-info";
    let text = `${c.original} -> ${c.corrected}: ${c.count} time(s)`;
    if (c.snippet) {
      const flat = c.snippet.replace(/\s+/g, " ").trim();
      text += `  -  "${flat.length > 80 ? flat.slice(0, 80) + "..." : flat}"`;
    }
    info.textContent = text;
    li.appendChild(info);
    correctionsListEl.appendChild(li);
  }
}

approveAllBtn.onclick = async () => {
  const undecided = proposals.filter((p) => p.approved === null);
  // "Approve all" means the routine ones are fine - it shouldn't sweep in
  // the two kinds this tool otherwise makes you look at: a guess below your
  // confidence threshold, and a file the vision model flagged as
  // handwriting (routed for review precisely because its category guess
  // isn't trusted). Those stay undecided for you to go through yourself.
  const needsYourEyes = undecided.filter((p) => p.low_confidence || p.needs_review);
  const remaining = undecided.filter((p) => !p.low_confidence && !p.needs_review).map((p) => p.id);
  if (!remaining.length) {
    setStatus(
      needsYourEyes.length
        ? `nothing to bulk-approve - ${needsYourEyes.length} proposal(s) need your eyes (low confidence or flagged for review).`
        : "nothing left to approve."
    );
    return;
  }
  const caveat = needsYourEyes.length
    ? `\n\n${needsYourEyes.length} more need your eyes (low confidence or flagged for review) and will be left undecided.`
    : "";
  if (!confirm(`Approve ${remaining.length} remaining proposal(s)?${caveat}`)) return;
  setStatus(`approving ${remaining.length} proposal(s)...`);
  for (const id of remaining) {
    try {
      const updated = await api("POST", `/api/proposals/${id}`, { action: "approve" });
      const idx = proposals.findIndex((p) => p.id === id);
      if (idx !== -1) proposals[idx] = updated;
    } catch (err) {
      setStatus(err.message);
      render();
      return;
    }
  }
  focusedId = firstUndecidedId();
  setStatus(`approved ${remaining.length} proposal(s).`);
  render();
};

// --- Taxonomy management ----------------------------------------------------

taxonomyBtn.onclick = async () => {
  if (!taxonomyPanelEl.hidden) {
    taxonomyPanelEl.hidden = true;
    return;
  }
  taxonomyPanelEl.hidden = false;
  await loadTaxonomy();
};

async function loadTaxonomy() {
  try {
    renderTaxonomy(await api("GET", "/api/taxonomy"));
  } catch (err) {
    setStatus(err.message);
  }
}

function renderTaxonomy(taxonomy) {
  taxonomyListEl.innerHTML = "";
  for (const entry of taxonomy) {
    taxonomyListEl.appendChild(renderTaxonomyRow(entry));
  }
}

function renderTaxonomyRow(entry) {
  // Category names are used directly (unencoded) in the URL path, matching
  // config.py's own tests - the backend's {category:path} route param is
  // specifically built to consume the literal "/" a category name contains.
  const li = document.createElement("li");
  li.className = "edit-row-item";

  const name = document.createElement("div");
  name.className = "edit-row-name";
  name.textContent = entry.category;

  const hint = document.createElement("textarea");
  hint.className = "edit-row-hint";
  hint.rows = 2;
  hint.value = entry.hint;

  const saveBtn = document.createElement("button");
  saveBtn.className = "small";
  saveBtn.textContent = "Save";
  saveBtn.onclick = async () => {
    try {
      await api("PUT", `/api/taxonomy/${entry.category}`, { hint: hint.value });
      setStatus(`updated ${entry.category}.`);
    } catch (err) {
      setStatus(err.message);
    }
  };

  const deleteBtn = document.createElement("button");
  deleteBtn.className = "small secondary";
  deleteBtn.textContent = "Delete";
  deleteBtn.onclick = async () => {
    if (!confirm(`Remove category "${entry.category}"? This never moves any already-organized files.`)) return;
    try {
      await api("DELETE", `/api/taxonomy/${entry.category}`);
      await loadTaxonomy();
    } catch (err) {
      setStatus(err.message);
    }
  };

  const actions = document.createElement("div");
  actions.className = "edit-row-actions";
  actions.appendChild(saveBtn);
  actions.appendChild(deleteBtn);

  li.appendChild(name);
  li.appendChild(hint);
  li.appendChild(actions);
  return li;
}

taxonomyAddBtn.onclick = async () => {
  const category = taxonomyNewCategoryEl.value.trim();
  const hint = taxonomyNewHintEl.value.trim();
  if (!category || !hint) {
    setStatus("category and hint are both required.");
    return;
  }
  try {
    await api("POST", "/api/taxonomy", { category, hint });
    taxonomyNewCategoryEl.value = "";
    taxonomyNewHintEl.value = "";
    await loadTaxonomy();
    setStatus(`added ${category}.`);
  } catch (err) {
    setStatus(err.message);
  }
};

// --- Custom rules management -------------------------------------------------

rulesBtn.onclick = async () => {
  if (!rulesPanelEl.hidden) {
    rulesPanelEl.hidden = true;
    return;
  }
  rulesPanelEl.hidden = false;
  await loadRules();
};

async function loadRules() {
  try {
    renderRules(await api("GET", "/api/rules"));
  } catch (err) {
    setStatus(err.message);
  }
}

function renderRules(rules) {
  rulesListEl.innerHTML = "";
  if (!rules.length) {
    const li = document.createElement("li");
    li.className = "history-empty";
    li.textContent = "no custom rules configured.";
    rulesListEl.appendChild(li);
    return;
  }
  for (const rule of rules) {
    rulesListEl.appendChild(renderRuleRow(rule));
  }
}

function renderRuleRow(rule) {
  const li = document.createElement("li");
  li.className = "edit-row-item";

  const name = document.createElement("div");
  name.className = "edit-row-name";
  name.textContent = rule.pattern;

  const category = document.createElement("input");
  category.type = "text";
  category.className = "edit-row-input";
  category.value = rule.category;

  const saveBtn = document.createElement("button");
  saveBtn.className = "small";
  saveBtn.textContent = "Save";
  saveBtn.onclick = async () => {
    try {
      await api("PUT", `/api/rules/${rule.pattern}`, { category: category.value });
      setStatus(`updated ${rule.pattern}.`);
    } catch (err) {
      setStatus(err.message);
    }
  };

  const deleteBtn = document.createElement("button");
  deleteBtn.className = "small secondary";
  deleteBtn.textContent = "Delete";
  deleteBtn.onclick = async () => {
    if (!confirm(`Remove rule "${rule.pattern}"?`)) return;
    try {
      await api("DELETE", `/api/rules/${rule.pattern}`);
      await loadRules();
    } catch (err) {
      setStatus(err.message);
    }
  };

  const actions = document.createElement("div");
  actions.className = "edit-row-actions";
  actions.appendChild(saveBtn);
  actions.appendChild(deleteBtn);

  li.appendChild(name);
  li.appendChild(category);
  li.appendChild(actions);
  return li;
}

rulesAddBtn.onclick = async () => {
  const pattern = rulesNewPatternEl.value.trim();
  const category = rulesNewCategoryEl.value.trim();
  if (!pattern || !category) {
    setStatus("pattern and category are both required.");
    return;
  }
  try {
    await api("POST", "/api/rules", { pattern, category });
    rulesNewPatternEl.value = "";
    rulesNewCategoryEl.value = "";
    await loadRules();
    setStatus(`added rule ${pattern}.`);
  } catch (err) {
    setStatus(err.message);
  }
};

async function loadHistory() {
  try {
    const batches = await api("GET", "/api/batches");
    renderHistory(batches);
  } catch (err) {
    setStatus(err.message);
  }
}

function renderHistory(batches) {
  historyListEl.innerHTML = "";
  if (!batches.length) {
    const li = document.createElement("li");
    li.className = "history-empty";
    li.textContent = "no batches recorded yet.";
    historyListEl.appendChild(li);
    return;
  }
  for (const b of batches) {
    historyListEl.appendChild(renderHistoryRow(b));
  }
}

function renderHistoryRow(b) {
  const li = document.createElement("li");
  li.className = "history-row";

  const info = document.createElement("div");
  info.className = "history-info";
  const when = new Date(b.timestamp).toLocaleString();
  const fullyReverted = b.reverted_count === b.file_count;
  const status = b.reverted_count === 0
    ? "active"
    : fullyReverted
      ? "fully reverted"
      : `${b.reverted_count}/${b.file_count} reverted`;
  info.textContent = `${when} - ${b.file_count} file(s) - ${status}`;

  const undoOneBtn = document.createElement("button");
  undoOneBtn.className = "small secondary";
  undoOneBtn.textContent = "Undo this batch";
  undoOneBtn.disabled = fullyReverted;
  undoOneBtn.onclick = () => undoOneBatch(b.batch_id);

  li.appendChild(info);
  li.appendChild(undoOneBtn);
  return li;
}

async function undoOneBatch(batchId) {
  setStatus(`undoing batch ${batchId}...`);
  try {
    await api("POST", "/api/undo", { batch_id: batchId });
    setStatus("undone.");
    await loadHistory(); // refresh so the row's status updates in place
  } catch (err) {
    setStatus(err.message);
  }
}

render();
