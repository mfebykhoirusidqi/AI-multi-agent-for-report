/**
 * app.js — Dark Matter Research Agent Frontend
 * SSE client + Markdown rendering
 */

'use strict';

/* ─── State ─────────────────────────────────────────────────────────────────── */
let currentReportMd = '';
let currentReportId = '';
let currentES = null;
let progress = 0;

const NODE_ORDER = ['fetcher', 'analyzer', 'writer', 'critic'];
const NODE_PROGRESS = { fetcher: 25, analyzer: 60, writer: 80, critic: 100 };

/* ─── Starfield — disabled in academic mode ──────────────────────────────────── */
// Starfield animation removed for clean academic aesthetic

/* ─── UI Helpers ─────────────────────────────────────────────────────────────── */
function $(id) { return document.getElementById(id); }

function setQuery(q) {
  $('query-input').value = q;
}

function toast(msg, type = 'info') {
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = msg;
  $('toasts').appendChild(el);
  setTimeout(() => el.remove(), 3200);
}

function setSysBadge(state) {
  const badge = $('sys-badge');
  const label = $('sys-label');
  badge.className = `sys-badge ${state}`;
  const labels = { ready:'Ready', running:'Running', complete:'Complete', error:'Error' };
  label.textContent = labels[state] || state;
}

function setNodeState(node, state) {
  const el = $(`node-${node}`);
  const badge = $(`badge-${node}`);
  if (!el || !badge) return;
  el.className   = `agent-node ${state}`;
  badge.className = `node-badge ${state}`;
  const labels = { idle:'Idle', active:'Running', done:'Done', error:'Error' };
  badge.textContent = labels[state] || state;
  if (state === 'active') {
    $(`fill-${node}`).style.width = '60%';
  } else if (state === 'done') {
    $(`fill-${node}`).style.width = '100%';
  }
}

function setNodeOutput(node, text) {
  const el = $(`out-${node}`);
  if (el) el.textContent = text;
}

function setProgress(pct) {
  progress = pct;
  $('prog-fill').style.width = `${pct}%`;
}

function logFeed(msg, cls = '') {
  const feed = $('log-feed');
  if (!feed) return;
  const line = document.createElement('div');
  line.className = `log-entry ${cls}`;
  const ts = new Date().toLocaleTimeString();
  line.textContent = `[${ts}] ${msg}`;
  feed.appendChild(line);
  feed.scrollTop = feed.scrollHeight;
}

function showPanel(id) {
  ['rp-placeholder', 'rp-loading', 'rp-report'].forEach(p => {
    const el = $(p);
    if (el) el.style.display = (p === id) ? 'flex' : 'none';
  });
}

function resetAgentNodes() {
  NODE_ORDER.forEach(n => {
    setNodeState(n, 'idle');
    setNodeOutput(n, '');
    $(`fill-${n}`).style.width = '0%';
  });
}

/* ─── Papers list ───────────────────────────────────────────────────────────── */
function renderPapers(papers) {
  const section = $('papers-section');
  const list = $('papers-list');
  if (!papers || !papers.length) return;

  section.style.display = 'block';
  list.innerHTML = '';
  papers.forEach((p, i) => {
    const div = document.createElement('div');
    div.className = 'paper-item';
    const authorsStr = p.authors?.join(', ') || '';
    div.innerHTML = `
      <div class="paper-title">[${i+1}] ${p.title}</div>
      <div class="paper-meta">
        <span class="arxiv-id" onclick="window.open('https://arxiv.org/abs/${p.arxiv_id}','_blank')">
          arXiv:${p.arxiv_id}
        </span>
        <span>${p.published}</span>
        ${authorsStr ? `<span>${authorsStr}</span>` : ''}
      </div>
    `;
    list.appendChild(div);
  });
}

/* ─── Report rendering ──────────────────────────────────────────────────────── */
function renderReport(markdown, score, reportId) {
  currentReportMd = markdown;
  currentReportId = reportId;

  $('score-num').textContent = score;
  $('report-id-label').textContent = `Report ID: ${reportId}`;

  // Score badge tier via CSS classes
  const badge = $('score-badge');
  badge.className = 'score-badge';
  if (score < 65) badge.classList.add('low');
  else if (score < 80) badge.classList.add('mid');

  // Render Markdown
  const html = marked.parse(markdown, { gfm: true, breaks: true });
  $('report-body').innerHTML = html;

  // Trigger MathJax
  if (window.MathJax) MathJax.typesetPromise([$('report-body')]);

  showPanel('rp-report');
}

/* ─── Actions ───────────────────────────────────────────────────────────────── */
function copyReport() {
  if (!currentReportMd) return;
  navigator.clipboard.writeText(currentReportMd)
    .then(() => toast('✅ Report copied to clipboard!', 'success'))
    .catch(() => toast('❌ Copy failed', 'error'));
}

function downloadReport() {
  if (!currentReportMd) return;
  const blob = new Blob([currentReportMd], { type: 'text/markdown' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `dark-matter-report-${currentReportId}.md`;
  a.click();
  URL.revokeObjectURL(url);
  toast('📥 Report downloaded!', 'success');
}

function resetUI() {
  if (currentES) { currentES.close(); currentES = null; }
  resetAgentNodes();
  setProgress(0);
  setSysBadge('ready');
  $('papers-section').style.display = 'none';
  $('papers-list').innerHTML = '';
  $('log-feed').innerHTML = '';
  currentReportMd = '';
  currentReportId = '';
  showPanel('rp-placeholder');

  const btn = $('analyze-btn');
  btn.disabled = false;
  btn.querySelector('.btn-idle').style.display = 'flex';
  btn.querySelector('.btn-running').style.display = 'none';
}

/* ─── Main: Start Analysis ───────────────────────────────────────────────────── */
async function startAnalysis() {
  const query     = $('query-input').value.trim();
  const maxPapers = parseInt($('papers-count').value);
  const topic     = $('topic-input').value.trim() || 'Dark Matter Research';

  if (!query || query.length < 3) {
    toast('⚠️ Enter a search query first', 'error');
    return;
  }

  // Close any existing SSE
  if (currentES) { currentES.close(); currentES = null; }

  // Reset UI
  resetAgentNodes();
  setProgress(0);
  setSysBadge('running');
  $('papers-section').style.display = 'none';
  $('log-feed').innerHTML = '';
  showPanel('rp-loading');

  // Update button
  const btn = $('analyze-btn');
  btn.disabled = true;
  btn.querySelector('.btn-idle').style.display = 'none';
  btn.querySelector('.btn-running').style.display = 'flex';

  $('loading-msg').textContent = 'Starting pipeline…';
  $('loading-sub').textContent = `Analyzing: "${query}"`;

  // POST request to trigger SSE
  try {
    const resp = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, max_papers: maxPapers, topic }),
    });

    if (!resp.ok) {
      const err = await resp.json();
      toast(`❌ API Error: ${err.detail || resp.statusText}`, 'error');
      resetUI();
      return;
    }

    // SSE via ReadableStream (SSE-starlette compatible)
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    async function readStream() {
      const { done, value } = await reader.read();
      if (done) {
        logFeed('Stream closed', 'ok');
        return;
      }

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const raw = line.slice(6).trim();
        if (!raw) continue;

        try {
          const evt = JSON.parse(raw);
          handleEvent(evt);
        } catch (e) {
          console.warn('Parse error:', e, raw);
        }
      }

      readStream();
    }

    readStream();

  } catch (err) {
    toast(`❌ Connection error: ${err.message}`, 'error');
    setSysBadge('error');
    resetUI();
  }
}

/* ─── SSE Event Handler ─────────────────────────────────────────────────────── */
function handleEvent(evt) {
  switch (evt.type) {

    case 'start': {
      logFeed(`🚀 ${evt.message}`, 'node');
      $('loading-msg').textContent = 'Pipeline running…';
      break;
    }

    case 'node_complete': {
      const node = evt.node;
      logFeed(`${evt.node_label || node} — done ✓`, 'ok');

      // Mark previous nodes done
      const idx = NODE_ORDER.indexOf(node);
      for (let i = 0; i < idx; i++) setNodeState(NODE_ORDER[i], 'done');
      setNodeState(node, 'done');

      // Mark next node active
      if (idx < NODE_ORDER.length - 1) setNodeState(NODE_ORDER[idx + 1], 'active');

      // Progress bar
      setProgress(NODE_PROGRESS[node] || progress);

      // Loading message
      const msgMap = {
        fetcher:  `🔬 Analyzing ${evt.papers_count} papers with Gemini…`,
        analyzer: `✍️  Synthesizing research report…`,
        writer:   `🧐 Running scientific peer review…`,
        critic:   `✅ Review complete! Score: ${evt.quality_score}/100`,
      };
      $('loading-msg').textContent = msgMap[node] || `${node} complete`;

      // Show papers after fetcher
      if (node === 'fetcher' && evt.papers?.length) renderPapers(evt.papers);

      // Show iteration info for writer
      if (node === 'writer' && evt.iteration > 1) {
        setNodeOutput('writer', `Revision ${evt.iteration} in progress…`);
        logFeed(`♻️  Writer revision #${evt.iteration}`, 'node');
      }

      // Show quality score after critic
      if (node === 'critic') {
        const score = evt.quality_score;
        setNodeOutput('critic', `Quality score: ${score}/100`);
        if (score < 80) {
          setNodeState('writer', 'active');
          logFeed(`🔄 Score ${score} < 80, requesting revision…`, 'node');
        }
      }
      break;
    }

    case 'complete': {
      setProgress(100);
      setSysBadge('complete');
      NODE_ORDER.forEach(n => setNodeState(n, 'done'));
      logFeed(`✅ Pipeline complete! Score: ${evt.quality_score}/100`, 'ok');

      const btn = $('analyze-btn');
      btn.disabled = false;
      btn.querySelector('.btn-idle').style.display = 'flex';
      btn.querySelector('.btn-running').style.display = 'none';

      toast(`🎉 Report ready! Quality: ${evt.quality_score}/100`, 'success');
      renderReport(evt.final_report || '', evt.quality_score, evt.report_id);
      break;
    }

    case 'error': {
      logFeed(`❌ ${evt.message}`, 'err');
      toast(evt.message, 'error');
      setSysBadge('error');
      $('loading-msg').textContent = 'Pipeline error';

      const btn = $('analyze-btn');
      btn.disabled = false;
      btn.querySelector('.btn-idle').style.display = 'flex';
      btn.querySelector('.btn-running').style.display = 'none';
      break;
    }
  }
}

/* ─── Init ───────────────────────────────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  setSysBadge('ready');
  showPanel('rp-placeholder');

  // Allow Enter key to start analysis
  $('query-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') startAnalysis();
  });
});
