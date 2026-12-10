/* ─────────────────────────────────────────────────────────────
   Clover chat client — streaming, reconnect-aware, zero deps.
   ───────────────────────────────────────────────────────────── */

const $ = (s, r = document) => r.querySelector(s);
const el = (t, c) => { const n = document.createElement(t); if (c) n.className = c; return n; };

const state = {
  convs: [],
  cur: null,
  busy: false,
  online: false,
  model: 'Clover-35B-A3B',
  think: true,
  mode: 'bd2',      // 'ar' | 'bd2' | 'bd3'（b3 长文会退化，默认用 b2）
  maxTokens: 512,
};

/* ── storage ─────────────────────────────────────────────── */
const KEY = 'clover.convs.v1';
function load() {
  try { state.convs = JSON.parse(localStorage.getItem(KEY) || '[]'); } catch { state.convs = []; }
  if (!state.convs.length) newConv();
  else state.cur = state.convs[0];
  renderConvs();
}
function save() {
  try { localStorage.setItem(KEY, JSON.stringify(state.convs.slice(0, 60))); } catch {}
}
function newConv() {
  const c = { id: 'c' + Date.now(), title: '新对话', msgs: [], at: Date.now() };
  state.convs.unshift(c);
  state.cur = c;
  save();
  renderConvs();
  return c;
}

/* ── markdown ────────────────────────────────────────────── */
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/* 单遍 tokenizer：每个位置只尝试一次，天然不会被二次替换 */
const KW = {
  js: 'const let var function return if else for while class new await async import export from default try catch throw typeof instanceof of in this null true false switch case break continue delete void do yield extends super static get set',
  ts: 'const let var function return if else for while class new await async import export from default try catch throw typeof interface type enum implements of in this null true false as readonly',
  py: 'def class return if elif else for while import from as with try except finally raise lambda None True False in not and or yield async await pass global nonlocal assert del is',
  sh: 'echo cd export set if then fi for do done local function return sudo apt pip curl git mkdir rm cp mv cat grep sed awk while case esac',
  rs: 'fn let mut const struct impl for while loop if else match return use pub mod enum trait self',
  go: 'func var const type struct interface for range if else return package import defer go chan map nil true false',
};
const kwset = (l) => new Set((KW[l] || KW.js).split(/\s+/).filter(Boolean));

const STR = /(["'`])(?:\\.|(?!\1)[^\\\n])*\1/y;
const NUM = /\b(?:0[xX][0-9a-fA-F]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)\b/y;
const FN  = /[A-Za-z_$][\w$]*(?=\s*\()/y;

function rulesFor(l) {
  const ks = kwset(l);
  const kw = new RegExp('\\b(?:' + [...ks].join('|') + ')\\b', 'y');
  const id = /[A-Za-z_$][\w$]*/y;

  if (l === 'html' || l === 'xml' || l === 'svg') return [
    [/<!--[\s\S]*?-->/y, 'c'],
    [/<\/?[A-Za-z][\w:-]*/y, 't'],
    [/[A-Za-z_:][\w:.-]*(?=\s*=)/y, 'f'],
    [STR, 's'],
    [/[=/>]+/y, 'p'],
  ];
  if (l === 'css' || l === 'scss' || l === 'less') return [
    [/\/\*[\s\S]*?\*\//y, 'c'],
    [STR, 's'],
    [/[.#][\w-]+/y, 't'],
    [/[a-zA-Z-]+(?=\s*:)/y, 'f'],
    [/#[0-9a-fA-F]{3,8}\b/y, 'n'],
    [/\b\d+(?:\.\d+)?(?:px|rem|em|%|vh|vw|s|ms|fr|deg)?\b/y, 'n'],
  ];
  if (l === 'json') return [
    [/"[^"\n]*"(?=\s*:)/y, 'f'],
    [/"[^"\n]*"/y, 's'],
    [/\b(?:true|false|null)\b/y, 'k'],
    [/-?\d+(?:\.\d+)?/y, 'n'],
  ];
  if (l === 'py' || l === 'python') return [
    [/#[^\n]*/y, 'c'],
    [/'''[\s\S]*?'''|"""[\s\S]*?"""/y, 's'],
    [STR, 's'],
    [kw, 'k'],
    [FN, 'f'],
    [id, 'p'],
    [NUM, 'n'],
  ];
  if (l === 'sh' || l === 'bash' || l === 'zsh' || l === 'console') return [
    [/#[^\n]*/y, 'c'],
    [STR, 's'],
    [kw, 'k'],
    [/\$\{?[\w@#?*]+\}?/y, 't'],
    [FN, 'f'],
    [id, 'p'],
    [NUM, 'n'],
  ];
  // js / ts / go / rs / java / 其它
  return [
    [/\/\/[^\n]*/y, 'c'],
    [/\/\*[\s\S]*?\*\//y, 'c'],
    [STR, 's'],
    [kw, 'k'],
    [FN, 'f'],
    [id, 'p'],
    [NUM, 'n'],
  ];
}

function hl(code, lang) {
  const l = (lang || '').toLowerCase();
  if (!code) return '';
  if (l === 'text' || l === 'txt' || l === 'log') return esc(code);
  const rules = rulesFor(l);
  let out = '', i = 0, guard = 0;
  while (i < code.length && guard++ < 200000) {
    const ch = code[i];
    if (ch === ' ' || ch === '\n' || ch === '\t' || ch === '\r') {
      let j = i;
      while (j < code.length && /[\s]/.test(code[j])) j++;
      out += esc(code.slice(i, j));
      i = j;
      continue;
    }
    let hit = false;
    for (const [re, cls] of rules) {
      re.lastIndex = i;
      const m = re.exec(code);
      if (m && m.index === i && m[0]) {
        out += cls === 'p' ? esc(m[0]) : `<span class="tk-${cls}">${esc(m[0])}</span>`;
        i += m[0].length; hit = true; break;
      }
    }
    if (hit) continue;
    out += esc(ch);
    i++;
  }
  return out;
}

function inline(s) {
  s = esc(s);
  s = s.replace(/`([^`]+)`/g, (m, c) => `<code class="inl">${c}</code>`);
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
  s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noreferrer">$1</a>');
  return s;
}

function md(text) {
  const lines = text.split('\n');
  let html = '', i = 0, para = [];
  const flush = () => {
    if (para.length) { html += `<p>${inline(para.join(' '))}</p>`; para = []; }
  };
  while (i < lines.length) {
    const line = lines[i];

    const fence = line.match(/^\s*```(\w*)\s*$/);
    if (fence) {
      flush();
      const lang = fence[1] || '';
      const buf = [];
      i++;
      while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) buf.push(lines[i++]);
      i++;
      const code = buf.join('\n');
      html += `<div class="cb"><div class="cb-head"><span>${lang || 'text'}</span>` +
        `<span class="grow"></span>` +
        `<button class="cb-copy" data-copy="1">复制</button></div>` +
        `<pre><code>${hl(code, lang)}</code></pre></div>`;
      continue;
    }

    if (/^\s*$/.test(line)) { flush(); i++; continue; }

    const h = line.match(/^(#{1,4})\s+(.*)$/);
    if (h) { flush(); html += `<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`; i++; continue; }

    if (/^\s*([-*_])\1{2,}\s*$/.test(line)) { flush(); html += '<hr>'; i++; continue; }

    if (/^\s*>/.test(line)) {
      flush();
      const buf = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) buf.push(lines[i++].replace(/^\s*>\s?/, ''));
      html += `<blockquote>${inline(buf.join(' '))}</blockquote>`;
      continue;
    }

    if (/^\s*[-*+]\s+/.test(line)) {
      flush(); html += '<ul>';
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i]))
        html += `<li>${inline(lines[i++].replace(/^\s*[-*+]\s+/, ''))}</li>`;
      html += '</ul>'; continue;
    }

    if (/^\s*\d+[.)]\s+/.test(line)) {
      flush(); html += '<ol>';
      while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i]))
        html += `<li>${inline(lines[i++].replace(/^\s*\d+[.)]\s+/, ''))}</li>`;
      html += '</ol>'; continue;
    }

    if (/^\s*\|.*\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
      flush();
      const cells = (r) => r.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
      const head = cells(lines[i]); i += 2;
      html += '<table><thead><tr>' + head.map((c) => `<th>${inline(c)}</th>`).join('') + '</tr></thead><tbody>';
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) {
        html += '<tr>' + cells(lines[i++]).map((c) => `<td>${inline(c)}</td>`).join('') + '</tr>';
      }
      html += '</tbody></table>'; continue;
    }

    para.push(line.trim());
    i++;
  }
  flush();
  return html;
}

/* ── rendering ───────────────────────────────────────────── */
const streamEl = $('#stream');
const heroEl = $('#hero');

function nearBottom() {
  return streamEl.scrollHeight - streamEl.scrollTop - streamEl.clientHeight < 140;
}
function toBottom(force) {
  if (force || nearBottom()) streamEl.scrollTop = streamEl.scrollHeight;
}

function hideHero() { if (heroEl && heroEl.isConnected) heroEl.remove(); }

function addUser(text) {
  hideHero();
  const m = el('div', 'msg user');
  const b = el('div', 'bubble');
  b.textContent = text;
  m.appendChild(b);
  streamEl.appendChild(m);
  toBottom(true);
}

function addBot() {
  const m = el('div', 'msg bot');
  m.innerHTML =
    `<div class="head">
       <div class="bmark"><svg viewBox="0 0 24 24"><path d="M15.6 6.1c-1.9-1.7-5.2-1.5-6.8.6-1.4 1.9-.6 4.4 1.6 5.3 2.4 1 4.9.3 6.3 2.2 1.3 1.8.4 4.1-1.6 4.9-2.2.9-4.8-.1-5.8-2.3" fill="none" stroke="url(#lg)" stroke-width="2.6" stroke-linecap="round"/></svg></div>
       <span class="name">Clover</span>
       <span class="tag">${esc(state.model)}</span>
       <span class="thinking-label" data-role="tlabel">思考中</span>
     </div>
     <details class="think" data-role="think" hidden><summary>推理过程</summary><div class="t-body"></div></details>
     <div class="body" data-role="body"><span class="caret"></span></div>
     <div class="msg-foot" data-role="foot"></div>`;
  streamEl.appendChild(m);
  toBottom(true);
  return m;
}

function renderConvs() {
  const list = $('#convList');
  list.innerHTML = '';
  const q = ($('#searchInput').value || '').trim().toLowerCase();
  state.convs.forEach((c) => {
    const hit = !q || c.title.toLowerCase().includes(q) ||
      c.msgs.some((m) => (m.content || '').toLowerCase().includes(q));
    if (!hit) return;
    const d = el('div', 'conv' + (c === state.cur ? ' active' : ''));
    d.innerHTML = `<span>${esc(c.title)}</span>`;
    d.onclick = () => { state.cur = c; renderConvs(); renderChat(); };
    list.appendChild(d);
  });
}

function renderChat() {
  streamEl.innerHTML = '';
  const c = state.cur;
  $('#chatTitle').textContent = c.title;
  if (!c.msgs.length) {
    streamEl.appendChild(heroEl);
    heroEl.style.display = '';
    return;
  }
  c.msgs.forEach((m) => {
    if (m.role === 'user') addUser(m.content);
    else {
      const n = addBot();
      $('[data-role=tlabel]', n).remove();
      $('[data-role=body]', n).innerHTML = md(m.content || '');
      finishMsg(n, m.content || '');
    }
  });
  toBottom(true);
}

function finishMsg(node, text) {
  const foot = $('[data-role=foot]', node);
  foot.classList.add('pin');
  foot.innerHTML = '';
  const cp = el('button', 'act');
  cp.innerHTML = '<svg viewBox="0 0 24 24" class="i"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h8"/></svg>复制';
  cp.onclick = () => { navigator.clipboard.writeText(text); cp.textContent = '已复制'; };
  foot.appendChild(cp);

  const htmlBlock = [...text.matchAll(/```(?:html|HTML)\s*\n([\s\S]*?)```/g)].map((m) => m[1]).pop();
  if (htmlBlock) {
    lastHtml = htmlBlock;
    const pv = el('button', 'act');
    pv.innerHTML = '<svg viewBox="0 0 24 24" class="i"><rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M3 9h18"/></svg>预览';
    pv.onclick = () => openPreview(htmlBlock);
    foot.appendChild(pv);
    $('#previewTab').disabled = false;
  }
}

/* ── preview ─────────────────────────────────────────────── */
let lastHtml = '';
function openPreview(html) {
  lastHtml = html;
  $('#preview').hidden = false;
  $('#pvFrame').srcdoc = html;
  $('#pvCode').textContent = html;
  $('#pvCode').hidden = true;
  $('#pvFrame').hidden = false;
  document.querySelectorAll('.ptab').forEach((t) => t.classList.toggle('active', t.dataset.pt === 'render'));
}
$('#previewTab').onclick = () => { if (lastHtml) openPreview(lastHtml); };
$('#pvClose').onclick = () => { $('#preview').hidden = true; };
$('#pvOpen').onclick = () => {
  const w = window.open('', '_blank');
  if (w) { w.document.write(lastHtml); w.document.close(); }
};
document.querySelectorAll('.ptab').forEach((t) => {
  t.onclick = () => {
    document.querySelectorAll('.ptab').forEach((x) => x.classList.toggle('active', x === t));
    const code = t.dataset.pt === 'code';
    $('#pvCode').hidden = !code;
    $('#pvFrame').hidden = code;
  };
});

/* ── health ──────────────────────────────────────────────── */
const dot = $('#liveDot');
function setOnline(ok, detail) {
  const loading = !ok && detail && detail.state === 'loading';
  state.online = ok;
  dot.className = 'live-dot ' + (ok ? 'on' : loading ? 'warn' : 'off');
  $('#connLabel').textContent = ok ? '已连接' : loading ? '加载中' : '离线';
  $('#whoSub').textContent = ok ? '本地 · T4 在线' : loading ? '本地 · 模型加载中' : '本地 · 未连接';
  if (detail && detail.model) {
    state.model = detail.model;
    $('#modelLabel').textContent = detail.model;
    $('#modelPill').title = detail.model;
  }
  const banner = $('#banner');
  banner.hidden = ok;
  if (!ok) {
    $('#bannerText').textContent = loading
      ? '模型正在加载（首次启动约 1 分钟）…'
      : state.busy ? '推理服务断开，正在尝试重连…' : '推理服务未连接（隧道可能已断开）';
    banner.querySelector('.banner-dot').style.background =
      loading ? 'var(--warn)' : 'var(--err)';
  }
}
async function health() {
  if (state.mode !== 'ar') return true;   // 擴散模式用另一條後端，不查 AR
  try {
    const r = await fetch('/api/health', { cache: 'no-store' });
    const j = await r.json();
    setOnline(!!j.ok, j);
    return !!j.ok;
  } catch {
    setOnline(false, { state: 'down' });
    return false;
  }
}
setInterval(() => { if (!state.busy) health(); }, 6000);

$('#bannerRetry').onclick = async () => {
  $('#bannerText').textContent = '正在重连…';
  const ok = await health();
  if (ok) $('#banner').hidden = true;
};

/* ── send ────────────────────────────────────────────────── */
const input = $('#input');
const sendBtn = $('#sendBtn');

function autoGrow() {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 190) + 'px';
  sendBtn.disabled = !input.value.trim() || state.busy;
}
input.addEventListener('input', autoGrow);
input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});


/* ── 平滑渲染（感知流畅度）─────────────────────────────────────
   块扩散一次定稿 2~3 个 token，后端是「一批一批」吐过来的。
   如果每批到了就立刻整段重绘，视觉上会一跳一跳。
   这里把到达的文本放进缓冲区，用 requestAnimationFrame 按稳定速率吐字：
     · 积压越多，吐得越快（保证不会落后超过 maxLag 秒）
     · 在词/标点边界切分，避免半个字抖动
   实际生成速度没变，但观感是连续打字，而不是一块一块地蹦。       */
class SmoothTyper {
  constructor(render, opts = {}) {
    this.render = render;
    this.shown = '';
    this.pending = '';
    this.cps = opts.cps || 60;          // 基础速率：字符/秒
    this.maxLag = opts.maxLag || 0.28;  // 允许的最大滞后（秒）
    this.raf = null;
    this.last = 0;
    this.done = false;
    this._waiters = [];
  }
  push(text) {
    if (!text) return;
    this.pending += text;
    if (!this.raf) this._loop(performance.now());
  }
  _rate() {
    // 要在一个 maxLag 窗口内消化完积压 -> 至少需要 backlog/maxLag 的速度
    return Math.max(this.cps, this.pending.length / this.maxLag);
  }
  _take(n) {
    // 尽量切在词边界，避免半个词闪一下
    if (n >= this.pending.length) return this.pending.length;
    const look = this.pending.slice(0, n + 10);
    let cut = -1;
    for (const ch of [' ', '\n', '。', '，', '、', '；', '：', '.', ',', ')', '）']) {
      const i = look.lastIndexOf(ch);
      if (i > cut) cut = i;
    }
    return cut > 0 ? cut + 1 : n;
  }
  _loop(now) {
    const dt = Math.min(0.12, Math.max(0.001, (now - this.last) / 1000));
    this.last = now;
    if (this.pending) {
      const n = this._take(Math.max(1, Math.round(this._rate() * dt)));
      this.shown += this.pending.slice(0, n);
      this.pending = this.pending.slice(n);
      this.render(this.shown);
    }
    if (this.pending || !this.done) {
      this.raf = requestAnimationFrame((t) => this._loop(t));
    } else {
      this.raf = null;
      const ws = this._waiters.splice(0);
      ws.forEach((fn) => fn(this.shown));
    }
  }
  finish() {
    this.done = true;
    if (this.pending && !this.raf) this._loop(performance.now());
    return this.drain();
  }
  drain() {
    if (!this.pending && this.done && !this.raf) return Promise.resolve(this.shown);
    return new Promise((res) => this._waiters.push(res));
  }
}

async function send() {
  const text = input.value.trim();
  if (!text || state.busy) return;
  const c = state.cur;
  if (!c.msgs.length) { c.title = text.slice(0, 26); $('#chatTitle').textContent = c.title; }
  c.msgs.push({ role: 'user', content: text });
  addUser(text);
  input.value = ''; autoGrow();
  renderConvs(); save();

  state.busy = true;
  sendBtn.classList.add('busy');
  sendBtn.disabled = true;

  const node = addBot();
  const bodyEl = $('[data-role=body]', node);
  const tlabel = $('[data-role=tlabel]', node);
  const thinkEl = $('[data-role=think]', node);
  const thinkBody = $('.t-body', thinkEl);

  let content = '', reasoning = '', t0 = 0, t1 = 0;

  // 思考内容直出（它本来就快），正文交给平滑器（避免一块一块地蹦）
  const typer = new SmoothTyper((shown) => {
    bodyEl.innerHTML = md(shown) + '<span class="caret"></span>';
    toBottom();
  });
  const paint = () => {
    if (reasoning && !thinkEl.open) thinkEl.hidden = false;
    thinkBody.textContent = reasoning;
    if (reasoning && !content) thinkEl.open = true;
  };

  try {
    /* ── 區塊擴散去噪模式 ─────────────────────────────── */
    if (state.mode !== 'ar') {
      tlabel.textContent = `擴散去噪中 · ${state.mode === 'bd2' ? 'b2' : 'b3'}（首次切換要載入模型，約 1 分鐘）`;
      bodyEl.innerHTML = '<span class="caret"></span>';
      const res = await fetch('/api/diffuse', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: text, steps: state.maxTokens }),
      });
      if (!res.ok || !res.body) throw new Error('http ' + res.status);
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      let meta = null;
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split('\n\n');
        buf = parts.pop() || '';
        for (const part of parts) {
          const line = part.split('\n').find((l) => l.startsWith('data:'));
          if (!line) continue;
          const payload = line.slice(5).trim();
          if (!payload || payload === '[DONE]') continue;
          let j; try { j = JSON.parse(payload); } catch { continue; }
          if (j.error) throw new Error(j.error);
          if (j.delta) {
            if (!t0) { t0 = performance.now(); tlabel?.remove(); }
            content += j.delta;
            typer.push(j.delta);
            t1 = performance.now();
          }
          if (j.done) meta = j;
        }
      }
      await typer.finish();
      content = content.trim() || '(沒有輸出)';
      bodyEl.innerHTML = md(content);
      c.msgs.push({ role: 'assistant', content });
      save();
      finishMsg(node, content);
      if (meta) {
        const rate = meta.tokens && meta.seconds ? (meta.tokens / meta.seconds).toFixed(1) : '?';
        $('#rateLabel').textContent = `${meta.seconds}s · ${rate} tok/s`;
        $('#connLabel').textContent = state.mode === 'bd2' ? '擴散 b2' : '擴散 b3';
      }
      return;
    }

    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: c.msgs.map((m) => ({ role: m.role, content: m.content })),
        think: state.think,
      }),
    });
    if (!res.ok || !res.body) throw new Error('http ' + res.status);

    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split('\n\n');
      buf = parts.pop() || '';
      for (const part of parts) {
        const line = part.split('\n').find((l) => l.startsWith('data:'));
        if (!line) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === '[DONE]') continue;
        let j; try { j = JSON.parse(payload); } catch { continue; }
        const d = j.choices?.[0]?.delta || {};
        if (d.reasoning_content) { reasoning += d.reasoning_content; }
        if (d.content) {
          if (!t0) { t0 = performance.now(); tlabel?.remove(); }
          content += d.content;
          typer.push(d.content);
        }
        if (d.content || d.reasoning_content) { t1 = performance.now(); paint(); }
      }
    }

    if (tlabel?.isConnected) tlabel.remove();
    thinkEl.open = false;
    if (!reasoning) thinkEl.hidden = true;
    bodyEl.innerHTML = md(content);
    c.msgs.push({ role: 'assistant', content });
    save();
    finishMsg(node, content);

    if (t0 && t1 > t0) {
      const n = Math.max(1, content.length / 2.6);
      const tps = n / ((t1 - t0) / 1000);
      $('#rateLabel').textContent = tps.toFixed(1) + ' tok/s';
    }
    setOnline(true);
  } catch (err) {
    if (tlabel?.isConnected) tlabel.remove();
    bodyEl.innerHTML = (content ? md(content) : '') +
      `<p style="color:#e0575b">连接中断：${esc(String(err.message || err))}</p>`;
    $('#banner').hidden = false;
    $('#bannerText').textContent = '推理服务断开，正在尝试重连…';
    setOnline(false);
    if (content) { c.msgs.push({ role: 'assistant', content }); save(); }
  } finally {
    state.busy = false;
    sendBtn.classList.remove('busy');
    autoGrow();
    health(true);
  }
}
sendBtn.onclick = send;

/* ── misc wiring ─────────────────────────────────────────── */
$('#newChat').onclick = () => {
  const c = newConv();
  $('#chatTitle').textContent = c.title;
  renderChat();
  input.focus();
};
$('#searchInput').addEventListener('input', renderConvs);
document.querySelectorAll('.sug').forEach((b) => {
  b.onclick = () => { input.value = b.dataset.p; autoGrow(); input.focus(); };
});
/* ── 模式选择：AR / BD·b2 / BD·b3 ─────────────────────────── */
const MODE_META = {
  ar:  { rate: 'T4', conn: '自回归', who: '本地 · 自回归', label: 'AR' },
  bd2: { rate: 'T4', conn: '擴散 b2', who: '本地 · 擴散 b2（穩）', label: 'BD·稳' },
  bd3: { rate: 'T4', conn: '擴散 b3', who: '本地 · 擴散 b3（快）', label: 'BD·快' },
};

function paintMode() {
  document.querySelectorAll('.mode-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.mode === state.mode);
  });
  const m = MODE_META[state.mode] || MODE_META.bd2;
  $('#connLabel').textContent = m.conn;
  $('#whoSub').textContent = m.who;
  // AR 支持深度思考；扩散不支持（模型没有 thinking 通道）
  const tb = $('#thinkBtn');
  const off = state.mode !== 'ar';
  tb.disabled = off;
  tb.style.opacity = off ? 0.45 : 1;
}

async function setMode(mode) {
  if (mode === state.mode || state.busy) return;
  state.mode = mode;
  paintMode();
  const sel = $('#modeSel');
  sel.classList.add('busy');
  document.querySelectorAll('.mode-btn').forEach((b) => (b.disabled = true));
  $('#connLabel').textContent = '切換中…（載入模型約 1 分鐘）';
  try {
    const r = await fetch('/api/mode', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode }),
    });
    const j = await r.json().catch(() => ({}));
    if (!j.ok) throw new Error(j.error || 'switch failed');
    $('#connLabel').textContent = (MODE_META[mode] || {}).conn || mode;
  } catch (e) {
    $('#connLabel').textContent = '切換失敗：' + e.message;
  } finally {
    sel.classList.remove('busy');
    document.querySelectorAll('.mode-btn').forEach((b) => (b.disabled = false));
  }
}

document.querySelectorAll('.mode-btn').forEach((b) => {
  b.onclick = () => setMode(b.dataset.mode);
});
paintMode();

$('#thinkBtn').onclick = () => {
  state.think = !state.think;
  const btn = $('#thinkBtn');
  btn.dataset.on = state.think ? '1' : '0';
  $('#thinkLabel').textContent = state.think ? '标准' : '关闭';
};
document.addEventListener('click', (e) => {
  const cp = e.target.closest('[data-copy]');
  if (cp) {
    const code = cp.closest('.cb')?.querySelector('code');
    if (code) { navigator.clipboard.writeText(code.innerText); cp.textContent = '已复制'; }
  }
});
window.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); $('#newChat').click(); }
});

/* ── boot ────────────────────────────────────────────────── */
load();
renderChat();
autoGrow();
health(true);
input.focus();
