const workspace = document.querySelector('.workspace');
const sidebar = document.querySelector('#sidebar');
const sidebarOpen = document.querySelector('#sidebar-open');
const sidebarClose = document.querySelector('#sidebar-close');
const welcomeOpen = document.querySelector('#welcome-open');
const conversation = document.querySelector('#conversation');
const composer = document.querySelector('#composer');
const input = document.querySelector('#message-input');
const sendButton = document.querySelector('#send-button');
const composerState = document.querySelector('#composer-state');
const cancelButton = document.querySelector('#cancel-button');
const notices = document.querySelector('#notices');
const liveWork = document.querySelector('#live-work');
const activeStatus = document.querySelector('#active-status');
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
let renderedVisualizationKeys = new Set();

function setSidebar(open) {
  workspace.classList.toggle('sidebar-visible', open);
  sidebar.setAttribute('aria-hidden', String(!open));
  sidebarOpen.setAttribute('aria-expanded', String(open));
  if (open) setTimeout(() => input.focus(), 340);
}

sidebarOpen.addEventListener('click', () => setSidebar(true));
sidebarClose.addEventListener('click', () => setSidebar(false));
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

function markdownBlocks(text, animate = false) {
  const lines = String(text).split(/\r?\n/);
  const output = [];
  let list = null;
  let index = 0;
  const closeList = () => {
    if (list) output.push(`</${list}>`);
    list = null;
  };
  for (const raw of lines) {
    const line = raw.trim();
    if (!line) { closeList(); continue; }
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
  if (message.role === 'assistant') {
    const details = document.createElement('details');
    details.className = 'work-details';
    const summary = document.createElement('summary');
    summary.textContent = elapsedLabel(message.elapsed_seconds);
    details.append(summary);
    if (message.processes?.length) {
      const list = document.createElement('ul');
      message.processes.forEach(process => {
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
  conversation.replaceChildren(...messages.map(message => messageElement(message, message.id === animateId)));
  conversation.append(liveWork);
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
    activeStatus.hidden = true;
    progressCard.hidden = true;
  }
}

function showStatus(label) {
  if (!label) return;
  liveWork.hidden = false;
  waitingCursor.hidden = false;
  activeStatus.textContent = label;
  activeStatus.hidden = false;
  scrollConversationToLatest();
}

function showProgress(label, percent) {
  liveWork.hidden = false;
  waitingCursor.hidden = false;
  activeStatus.hidden = true;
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
  if (visualization.mode) parameters.set('mode', visualization.mode);
  return `/visualizations/${encodeURIComponent(visualization.key)}/${encodeURIComponent(filename)}?${parameters}`;
}

function selectVisualization(key) {
  const visualization = state?.visualizations?.find(item => item.key === key);
  if (!visualization) return;
  rail.querySelectorAll('.visualization-tab').forEach(tab => tab.classList.toggle('active', tab.dataset.key === key));
  frame.src = visualizationUrl(visualization);
  frame.hidden = false;
  welcome.hidden = true;
}

function renderVisualizations(visualizations, activeKey, animateNew = false) {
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
  if (visualizations.length) selectVisualization(activeKey || visualizations.at(-1).key);
  else { frame.hidden = true; welcome.hidden = false; }
}

async function refreshState({animateLast = false, animateTabs = false} = {}) {
  const response = await fetch('/api/state', {cache: 'no-store'});
  if (!response.ok) throw new Error('Unable to load Vaxim state');
  const next = await response.json();
  const previousAssistantIds = new Set((state?.messages || []).filter(item => item.role === 'assistant').map(item => item.id));
  state = next;
  const newest = animateLast ? [...next.messages].reverse().find(item => item.role === 'assistant' && !previousAssistantIds.has(item.id)) : null;
  renderMessages(next.messages, newest?.id || null);
  renderVisualizations(next.visualizations, next.active_visualization, animateTabs);
  setBusy(next.busy);
  cancelButton.hidden = !next.cancellable;
  lastEventId = Math.max(lastEventId, ...next.events.map(item => item.id), 0);
}

function appendOptimisticUser(text) {
  const temporary = {id: `temporary-${Date.now()}`, role: 'user', text};
  conversation.insertBefore(messageElement(temporary), liveWork);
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

function connectEvents() {
  const stream = new EventSource(`/api/events?after=${lastEventId}`);
  stream.onmessage = async event => {
    const item = JSON.parse(event.data);
    lastEventId = Math.max(lastEventId, item.id);
    if (item.kind === 'status') showStatus(item.label);
    if (item.kind === 'progress') showProgress(item.label, item.percent);
    if (item.kind === 'fallback') showNotice('fallback', item.text);
    if (item.kind === 'job') { showNotice('job', item.label); cancelButton.hidden = false; }
    if (item.kind === 'visualization') await refreshState({animateTabs: true});
    if (item.kind === 'response') await refreshState({animateLast: true, animateTabs: true});
  };
  stream.onerror = () => {
    stream.close();
    setTimeout(connectEvents, 1800);
  };
}

refreshState().then(connectEvents).catch(() => showNotice('fallback', 'Vaxim could not restore the local session'));
setSidebar(false);
