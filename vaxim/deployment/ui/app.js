const workspace = document.querySelector('.workspace');
const sidebar = document.querySelector('#sidebar');
const sidebarOpen = document.querySelector('#sidebar-open');
const sidebarClose = document.querySelector('#sidebar-close');
const scenarioMenuButton = document.querySelector('#scenario-menu-button');
const scenarioMenu = document.querySelector('#scenario-menu');
const welcomeOpen = document.querySelector('#welcome-open');
const conversation = document.querySelector('#conversation');
const composer = document.querySelector('#composer');
const input = document.querySelector('#message-input');
const sendButton = document.querySelector('#send-button');
const composerState = document.querySelector('#composer-state');
const cancelButton = document.querySelector('#cancel-button');
const notices = document.querySelector('#notices');
const messageHistory = document.querySelector('#message-history');
const liveWork = document.querySelector('#live-work');
const statusLine = document.querySelector('#status-line');
const progressCard = document.querySelector('#progress-card');
const progressLabel = document.querySelector('#progress-label');
const progressPercent = document.querySelector('#progress-percent');
const progressFill = document.querySelector('#progress-fill');
const waitingCursor = document.querySelector('#waiting-cursor');
const rail = document.querySelector('#visualization-rail');
const frame = document.querySelector('#visualization-frame');
const welcome = document.querySelector('#welcome');

let state = null;
let busy = false;
let lastEventId = 0;
let eventStream = null;
let eventReconnectTimer = null;
let renderedVisualizationKeys = new Set();
let stateReconcileTimer = null;
// Progress refreshes occur while a job is running.  Keep a person's chosen
// tab locally instead of snapping back to the scenario's initial tab on each
// refresh.
let selectedVisualizationKey = null;

function reconcileActiveTurn() {
  if (stateReconcileTimer !== null) return;
  const reconcile = async () => {
    stateReconcileTimer = null;
    try {
      // SSE is the fast path.  This bounded polling fallback repairs the UI
      // when the first response arrives before its EventSource connection is
      // ready or while it is reconnecting.
      await refreshState({animateLast: true, animateTabs: true});
    } catch (_) {
      // Keep the live state visible and retry while the server reports work.
    }
    if (busy) stateReconcileTimer = setTimeout(reconcile, 750);
  };
  stateReconcileTimer = setTimeout(reconcile, 350);
}

function setSidebar(open) {
  workspace.classList.toggle('sidebar-visible', open);
  sidebar.setAttribute('aria-hidden', String(!open));
  sidebarOpen.setAttribute('aria-expanded', String(open));
  if (open) setTimeout(() => input.focus(), 340);
}

sidebarOpen.addEventListener('click', () => setSidebar(true));
sidebarClose.addEventListener('click', () => setSidebar(false));
scenarioMenuButton.addEventListener('click', event => {
  event.stopPropagation();
  const open = scenarioMenu.hidden;
  scenarioMenu.hidden = !open;
  scenarioMenuButton.setAttribute('aria-expanded', String(open));
});
document.addEventListener('click', event => {
  if (!scenarioMenu.hidden && !scenarioMenu.contains(event.target)) {
    scenarioMenu.hidden = true;
    scenarioMenuButton.setAttribute('aria-expanded', 'false');
  }
});
welcomeOpen.addEventListener('click', () => setSidebar(true));
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && workspace.classList.contains('sidebar-visible')) setSidebar(false);
});

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, character => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[character]));
}

function inlineMarkdown(value) {
  return escapeHtml(value)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/__([^_]+)__/g, '<strong>$1</strong>')
    .replace(/\*([^*]+)\*/g, '<em>$1</em>')
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
}

function markdownTableCells(raw) {
  const line = raw.trim();
  const cells = [];
  let cell = '';
  let lastSeparator = -1;
  for (let position = 0; position < line.length; position++) {
    const character = line[position];
    if (character === '\\' && /[\\|]/.test(line[position + 1] || '')) {
      cell += line[++position];
    } else if (character === '|') {
      cells.push(cell.trim());
      cell = '';
      lastSeparator = position;
    } else {
      cell += character;
    }
  }
  if (lastSeparator < 0) return null;
  cells.push(cell.trim());
  if (line.startsWith('|')) cells.shift();
  if (lastSeparator === line.length - 1) cells.pop();
  return cells.length ? cells : null;
}

function markdownBlocks(text, animate = false) {
  const lines = String(text).split(/\r?\n/);
  const output = [];
  let list = null;
  let index = 0;
  const closeList = () => {
    if (list) output.push(`</${list}>`);
    list = null;
  };
  const nextContent = start => {
    while (start < lines.length && !lines[start].trim()) start++;
    return start;
  };
  const reveal = () => animate ? ` class="reveal-line" style="--line-index:${index++}"` : '';
  for (let position = 0; position < lines.length; position++) {
    const line = lines[position].trim();
    if (!line) { closeList(); continue; }
    const fence = line.match(/^(`{3,}|~{3,})/);
    if (fence) {
      closeList();
      const code = [];
      const closingFence = new RegExp(`^${fence[1][0]}{${fence[1].length},}\\s*$`);
      while (++position < lines.length && !closingFence.test(lines[position].trim())) code.push(lines[position]);
      output.push(`<pre${reveal()}><code>${escapeHtml(code.join('\n'))}</code></pre>`);
      continue;
    }
    const headers = markdownTableCells(line);
    const separatorPosition = nextContent(position + 1);
    const separators = markdownTableCells(lines[separatorPosition] || '');
    if (headers && separators && headers.length === separators.length && separators.every(cell => /^:?-{3,}:?$/.test(cell))) {
      closeList();
      const alignments = separators.map(cell => cell.startsWith(':') && cell.endsWith(':') ? 'center' : cell.endsWith(':') ? 'right' : 'left');
      const row = (cells, header = false) => '<tr>' + headers.map((_, column) => {
        const tag = header ? 'th' : 'td';
        return `<${tag}${header ? ' scope="col"' : ''} style="text-align:${alignments[column]}">${inlineMarkdown(cells[column] || '')}</${tag}>`;
      }).join('') + '</tr>';
      const rows = [];
      position = separatorPosition;
      while (true) {
        const rowPosition = nextContent(position + 1);
        const cells = markdownTableCells(lines[rowPosition] || '');
        if (!cells || /^(`{3,}|~{3,})/.test(lines[rowPosition].trim())) break;
        rows.push(row(cells));
        position = rowPosition;
      }
      output.push(`<div class="markdown-table${animate ? ' reveal-line' : ''}"${animate ? ` style="--line-index:${index++}"` : ''} role="region" aria-label="Table" tabindex="0"><table><thead>${row(headers, true)}</thead><tbody>${rows.join('')}</tbody></table></div>`);
      continue;
    }
    const bullet = line.match(/^--?\s+(.+)/) || line.match(/^\*\s+(.+)/);
    const numbered = line.match(/^\d+[.)]\s+(.+)/);
    if (bullet || numbered) {
      const kind = numbered ? 'ol' : 'ul';
      if (list !== kind) { closeList(); output.push(`<${kind}>`); list = kind; }
      output.push(`<li${animate ? ` class="reveal-line" style="--line-index:${index++}"` : ''}>${inlineMarkdown((bullet || numbered)[1])}</li>`);
      continue;
    }
    closeList();
    const heading = line.match(/^(#{1,3})\s+(.+)/);
    const tag = heading ? `h${heading[1].length + 2}` : 'p';
    const content = inlineMarkdown(heading ? heading[2] : line);
    output.push(`<${tag}${animate ? ` class="reveal-line" style="--line-index:${index++}"` : ''}>${content}</${tag}>`);
  }
  closeList();
  return output.join('');
}

function elapsedLabel(seconds) {
  const whole = Math.max(0, Math.round(Number(seconds) || 0));
  const minutes = Math.floor(whole / 60);
  const remainder = whole % 60;
  return minutes ? `Worked for ${minutes}m ${remainder}s` : `Worked for ${remainder}s`;
}

function messageElement(message, animate = false) {
  const article = document.createElement('article');
  article.className = `message ${message.role}`;
  article.dataset.messageId = message.id || '';
  if (message.role === 'assistant' && message.presentation !== 'progress') {
    const details = document.createElement('details');
    details.className = 'work-details';
    const summary = document.createElement('summary');
    summary.textContent = elapsedLabel(message.elapsed_seconds);
    details.append(summary);
    if (message.processes?.length || message.progress_checks?.length) {
      const list = document.createElement('ul');
      [...(message.processes || []), ...(message.progress_checks || [])].forEach(process => {
        const item = document.createElement('li');
        item.textContent = process;
        list.append(item);
      });
      details.append(list);
    }
    article.append(details);
  }
  const body = document.createElement('div');
  body.className = 'message-body';
  body.innerHTML = message.role === 'assistant' ? markdownBlocks(message.text, animate) : escapeHtml(message.text);
  article.append(body);
  return article;
}

function renderMessages(messages, animateId = null) {
  // Keep liveWork mounted. Replacing the whole conversation used to detach it
  // on every state refresh, which could restart the border animation mid-lap.
  messageHistory.replaceChildren(...messages.map(message => messageElement(message, message.id === animateId)));
  scrollConversationToLatest();
}

function scrollConversationToLatest() {
  requestAnimationFrame(() => { conversation.scrollTop = conversation.scrollHeight; });
}

function setBusy(value) {
  busy = value;
  input.disabled = value;
  sendButton.disabled = value || !input.value.trim();
  composerState.textContent = value ? 'Vaxim is working' : '';
  cancelButton.hidden = true;
  liveWork.hidden = !value;
  waitingCursor.hidden = !value;
  if (!value) {
    statusLine.hidden = true;
    progressCard.hidden = true;
  }
}

function showStatus(label) {
  if (!label) return;
  liveWork.hidden = false;
  waitingCursor.hidden = true;
  statusLine.hidden = false;
  statusLine.textContent = label;
  progressCard.hidden = true;
  scrollConversationToLatest();
}

function showProgress(label, percent) {
  liveWork.hidden = false;
  waitingCursor.hidden = true;
  statusLine.hidden = true;
  progressCard.hidden = false;
  progressLabel.textContent = label;
  progressPercent.textContent = `${percent}%`;
  progressFill.style.width = `${percent}%`;
  scrollConversationToLatest();
}

function showNotice(kind, text) {
  const notice = document.createElement('div');
  notice.className = `notice ${kind}`;
  const label = document.createElement('span');
  label.textContent = text;
  notice.append(label);
  notices.prepend(notice);
  setTimeout(() => notice.remove(), 6000);
}

function visualizationUrl(visualization) {
  const filename = String(visualization.path).split(/[\\/]/).pop();
  const parameters = new URLSearchParams({embed: 'workspace'});
  // The server deliberately presents a stable route for a visualization
  // slot.  Add its owning scenario and artifact to the iframe URL so a
  // county switch always navigates the frame, even when both maps have the
  // same generated filename (for example split_triangle_triangle_map.html).
  if (state?.scenario_id) parameters.set('scenario', state.scenario_id);
  if (visualization.artifact_id) parameters.set('artifact', visualization.artifact_id);
  if (visualization.mode) parameters.set('mode', visualization.mode);
  return `/visualizations/${encodeURIComponent(visualization.key)}/${encodeURIComponent(filename)}?${parameters}`;
}

function selectVisualization(key) {
  const visualization = state?.visualizations?.find(item => item.key === key);
  if (!visualization) return;
  selectedVisualizationKey = key;
  rail.querySelectorAll('.visualization-tab').forEach(tab => tab.classList.toggle('active', tab.dataset.key === key));
  const nextUrl = visualizationUrl(visualization);
  // State refreshes also arrive while a task reports its live progress.  Do
  // not navigate an already-loaded map for those UI-only updates: assigning
  // the same iframe src still restarts the visualization in the browser.
  if (frame.dataset.visualizationUrl !== nextUrl) {
    frame.src = nextUrl;
    frame.dataset.visualizationUrl = nextUrl;
  }
  frame.hidden = false;
  welcome.hidden = true;
}

let lastServerVisualization = null;
function renderVisualizations(visualizations, activeKey, animateNew = false) {
  const active = visualizations.find(item => item.key === activeKey);
  const serverVisualization = active ? `${state?.scenario_id}:${active.key}:${active.artifact_id}:${active.path}` : null;
  const newOutput = serverVisualization !== lastServerVisualization;
  lastServerVisualization = serverVisualization;
  const newKeys = new Set(visualizations.map(item => item.key));
  rail.hidden = visualizations.length === 0;
  rail.replaceChildren(...visualizations.map(visualization => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'visualization-tab';
    if (animateNew && !renderedVisualizationKeys.has(visualization.key)) button.classList.add('new');
    button.dataset.key = visualization.key;
    button.textContent = visualization.label;
    button.addEventListener('click', () => selectVisualization(visualization.key));
    return button;
  }));
  renderedVisualizationKeys = newKeys;
  const retainedKey = visualizations.some(item => item.key === selectedVisualizationKey)
    ? selectedVisualizationKey
    : null;
  if (visualizations.length) selectVisualization((newOutput && activeKey) || retainedKey || activeKey || visualizations.at(-1).key);
  else { frame.hidden = true; welcome.hidden = false; }
}

function scenarioTimestamp(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? '' : new Intl.DateTimeFormat(undefined, {
    month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit',
  }).format(date);
}

function renderScenarioMenu(scenarios) {
  scenarioMenu.replaceChildren(...scenarios.map(scenario => {
    const item = document.createElement('div');
    item.className = 'scenario-menu-item';
    item.classList.toggle('active', scenario.scenario_id === state?.scenario_id);
    const select = document.createElement('button');
    select.type = 'button';
    select.role = 'menuitem';
    select.className = 'scenario-select';
    select.setAttribute('aria-label', `Open ${scenario.label}`);
    const label = document.createElement('span');
    label.className = 'scenario-menu-label';
    label.textContent = scenario.label;
    const timestamp = document.createElement('time');
    timestamp.className = 'scenario-menu-time';
    timestamp.dateTime = scenario.updated_at;
    timestamp.textContent = scenarioTimestamp(scenario.updated_at);
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'scenario-delete';
    remove.setAttribute('aria-label', `Delete ${scenario.label}`);
    remove.textContent = '🗑';
    remove.addEventListener('click', event => {
      event.stopPropagation();
      deleteScenario(scenario.scenario_id, scenario.label);
    });
    select.append(label, timestamp);
    select.addEventListener('click', () => activateScenario(scenario.scenario_id));
    item.append(select, remove);
    return item;
  }));
  const newItem = document.createElement('button');
  newItem.type = 'button';
  newItem.role = 'menuitem';
  newItem.className = 'scenario-menu-new';
  newItem.textContent = '+ New scenario';
  newItem.addEventListener('click', createScenario);
  scenarioMenu.append(newItem);
}

async function activateScenario(scenarioId) {
  if (busy || scenarioId === state?.scenario_id) return;
  stopEvents();
  try {
    const response = await fetch('/api/scenarios/select', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({scenario_id: scenarioId}),
    });
    if (!response.ok) throw new Error(await response.text());
    scenarioMenu.hidden = true;
    scenarioMenuButton.setAttribute('aria-expanded', 'false');
    await refreshState();
  } catch (error) { showNotice('fallback', 'Vaxim could not open that saved scenario'); }
  finally { if (!eventStream) connectEvents(); }
}

async function createScenario() {
  if (busy) return;
  stopEvents();
  try {
    const response = await fetch('/api/scenarios', {method: 'POST'});
    if (!response.ok) throw new Error(await response.text());
    scenarioMenu.hidden = true;
    scenarioMenuButton.setAttribute('aria-expanded', 'false');
    await refreshState();
  } catch (error) { showNotice('fallback', 'Vaxim could not start a new scenario'); }
  finally { if (!eventStream) connectEvents(); }
}

async function deleteScenario(scenarioId, label) {
  if (busy) return;
  if (!window.confirm(`Delete ${label}? This cannot be undone.`)) return;
  stopEvents();
  try {
    const response = await fetch('/api/scenarios/delete', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({scenario_id: scenarioId}),
    });
    if (response.status === 404) {
      showNotice('fallback', 'Restart Vaxim once to enable scenario deletion');
      return;
    }
    if (!response.ok) throw new Error(await response.text());
    await refreshState();
  } catch (error) { showNotice('fallback', 'Vaxim could not delete that saved scenario'); }
  finally { if (!eventStream) connectEvents(); }
}

async function refreshState({animateLast = false, animateTabs = false} = {}) {
  const response = await fetch('/api/state', {cache: 'no-store'});
  if (!response.ok) throw new Error('Unable to load Vaxim state');
  const next = await response.json();
  const scenarioChanged = next.scenario_id !== state?.scenario_id;
  if (scenarioChanged) selectedVisualizationKey = null;
  const previousAssistantIds = new Set((state?.messages || []).filter(item => item.role === 'assistant').map(item => item.id));
  state = next;
  const newest = animateLast ? [...next.messages].reverse().find(item => item.role === 'assistant' && !previousAssistantIds.has(item.id)) : null;
  renderMessages(next.messages, newest?.id || null);
  renderVisualizations(next.visualizations, next.active_visualization, animateTabs);
  renderScenarioMenu(next.scenarios || []);
  setBusy(next.busy);
  if (next.busy && next.live_event) {
    if (next.live_event.kind === 'progress') showProgress(next.live_event.label, next.live_event.percent);
    else if (next.live_event.kind === 'status') showStatus(next.live_event.label);
  }
  cancelButton.hidden = !next.cancellable;
  // Event IDs belong to individual scenarios.  A scenario's existing events
  // are history, so reset its cursor while retaining the current cursor when
  // merely refreshing the same scenario.
  lastEventId = scenarioChanged
    ? Math.max(...next.events.map(item => item.id), 0)
    : Math.max(lastEventId, ...next.events.map(item => item.id), 0);
}

function appendOptimisticUser(text) {
  const temporary = {id: `temporary-${Date.now()}`, role: 'user', text};
  // State refreshes replace this list with the persisted conversation.  Keep
  // the temporary bubble in that list so the real saved message replaces it
  // instead of leaving a second copy next to the live-work panel.
  messageHistory.append(messageElement(temporary));
  scrollConversationToLatest();
}

async function submitMessage() {
  const message = input.value.trim();
  if (!message || busy) return;
  input.value = '';
  appendOptimisticUser(message);
  setBusy(true);
  showStatus('Selecting agent');
  try {
    const response = await fetch('/api/messages', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message}),
    });
    if (!response.ok) throw new Error(await response.text());
    reconcileActiveTurn();
  } catch (error) {
    showNotice('fallback', 'Vaxim could not start this request');
    setBusy(false);
    await refreshState();
  }
}

composer.addEventListener('submit', event => { event.preventDefault(); submitMessage(); });
cancelButton.addEventListener('click', async () => {
  cancelButton.disabled = true;
  try {
    const response = await fetch('/api/cancel', {method: 'POST'});
    if (!response.ok) throw new Error(await response.text());
    showStatus('Stopping current task');
  } catch (error) {
    showNotice('fallback', 'No active task could be stopped');
  } finally {
    cancelButton.disabled = false;
  }
});
input.addEventListener('input', () => { sendButton.disabled = busy || !input.value.trim(); });
input.addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    submitMessage();
  }
});

function stopEvents() {
  if (eventReconnectTimer !== null) clearTimeout(eventReconnectTimer);
  eventReconnectTimer = null;
  if (eventStream) eventStream.close();
  eventStream = null;
}

function connectEvents() {
  if (eventStream) return;
  const stream = new EventSource(`/api/events?after=${lastEventId}`);
  eventStream = stream;
  const scenarioId = state?.scenario_id;
  stream.onmessage = async event => {
    if (stream !== eventStream || scenarioId !== state?.scenario_id) return;
    const item = JSON.parse(event.data);
    lastEventId = Math.max(lastEventId, item.id);
    if (item.kind === 'status') showStatus(item.label);
    if (item.kind === 'progress') showProgress(item.label, item.percent);
    if (item.kind === 'fallback') showNotice('fallback', item.text);
    if (item.kind === 'chat') await refreshState({animateLast: true});
    if (item.kind === 'job') { showNotice('job', item.label); cancelButton.hidden = false; }
    if (item.kind === 'visualization') await refreshState({animateTabs: true});
    if (item.kind === 'response') await refreshState({animateLast: true, animateTabs: true});
  };
  stream.onerror = () => {
    stream.close();
    if (stream !== eventStream) return;
    eventStream = null;
    // Reconcile saved state before reconnecting so a completed response is
    // not left behind the client-only "Selecting agent" stage.
    refreshState({animateLast: true, animateTabs: true})
      .catch(() => {})
      .finally(() => {
        eventReconnectTimer = setTimeout(() => {
          eventReconnectTimer = null;
          connectEvents();
        }, 1800);
      });
  };
}

refreshState().then(connectEvents).catch(() => showNotice('fallback', 'Vaxim could not restore the local session'));
setSidebar(false);
