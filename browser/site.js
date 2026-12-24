import { animate, inView, reveal, stagger, still } from './reveal.js';
const $ = s => document.querySelector(s), EASE = [.22, 1, .36, 1];
const make = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

// Names for the first tabs were written by hand after reading the examples. The model only gives numbers.
const PICKED = [[1843, 'Places'], [2536, 'Feelings'], [328, 'Broken things'], [1232, 'Family'], [2904, 'Tasty food'], [696, 'Dancing about'], [3022, 'Ways to ruin it'], [1935, 'Comparing']];
// Validation loss against millions of tokens, from runs/*/log.jsonl.
const LOSS = {"tiny":[[1.23,4.402],[2.46,3.731],[3.69,3.46],[4.92,3.308],[6.14,3.208],[7.37,3.148],[8.6,3.112],[9.83,3.091],[9.99,3.09]],"small":[[1.23,4.025],[2.46,3.461],[3.69,3.223],[4.92,3.084],[6.14,2.991],[7.37,2.926],[8.6,2.886],[9.83,2.862],[9.99,2.86]],"medium":[[1.23,3.732],[2.46,3.234],[3.69,3.011],[4.92,2.863],[6.14,2.758],[7.37,2.683],[8.6,2.634],[9.83,2.607],[9.99,2.604]]};
// Penalty, features on per token, share of variance kept. From the sweep in the README.
const SWEEP = [[.01, 232.9, 83.6], [.5, 176, 80.2], [1, 126.8, 77], [2, 75.1, 63.7], [4, 28.3, 37.1], [8, 5.5, -13.1]];

/** The stories hold some badly decoded quote marks, and the model saw them that way. Show the mark that was meant. */
const show = t => t.replace(/â|€/g, '').replace(/œ/g, '“').replace(/™/g, '’').replace(/\s*\n\s*/g, ' ').replace(/^·$/, ' / ');
const plain = t => show(t).trim().toLowerCase();
const word = e => show(e.t[e.p]).trim() || '⏎';

let feats = [], by = new Map(), words = new Map(), now = null, playing = !still, timer = 0;
const label = f => [...new Set(f.examples.map(word))].slice(0, 3).join(', ');

function open(id, { tabs = null, quiet = false } = {}) {
  const f = by.get(id); if (!f) return; now = id;
  if (tabs) drawTabs(tabs);
  $('#tabs').querySelectorAll('button').forEach(b => { const on = +b.dataset.id === id; b.setAttribute('aria-pressed', on); if (on && !quiet) { const box = $('#tabs'); box.scrollTo({ left: b.offsetLeft - box.clientWidth / 2 + b.offsetWidth / 2, behavior: still ? 'auto' : 'smooth' }); } });
  const one = Math.round(1 / f.density);
  $('#name').replaceChildren('Switch ', make('b', '', '#' + f.id), `, on for about 1 word in ${one}`);
  const rows = f.examples.map(e => {
    const li = make('li'), ctx = make('div', 'ctx');
    e.t.slice(0, -1).forEach((t, i) => { const s = show(t); if (!s) return; if (/^\s/.test(s)) ctx.append(make('span', '', ' ')); if (!s.trim()) return; const b = make('button', 't', s.trim()), v = Math.min(1, e.v[i] / f.max); b.type = 'button'; b.tabIndex = -1; if (s === ' / ') ctx.append(make('span', '', ' ')); if (s === ' / ') b.classList.add('brk'); if (v > .03) { b.classList.add('on'); b.style.setProperty('--v', Math.round(12 + v * 88)); if (v > .6) b.classList.add('hi'); } b.dataset.w = plain(t); ctx.append(b); });
    const hit = make('button', 'hit', word(e)); hit.type = 'button'; hit.dataset.w = plain(e.t[e.p]); hit.title = `Strength ${e.a.toFixed(1)}`; li.append(ctx, hit); return li;
  });
  $('#rows').replaceChildren(...rows); mark();
  if (still) return;
  animate(rows.map(r => r.firstChild), { x: [-70, 0], opacity: [0, 1] }, { duration: .7, delay: stagger(.045), ease: EASE });
  animate(rows.map(r => r.lastChild), { scale: [.4, 1], opacity: [0, 1] }, { type: 'spring', stiffness: 420, damping: 24, delay: stagger(.045, { startDelay: .16 }) });
}
function drawTabs(list) {
  $('#tabs').replaceChildren(...list.map(([id, name, n]) => { const b = make('button', '', name); b.type = 'button'; b.dataset.id = id; if (n) b.append(make('small', '', n)); b.onclick = () => { stop(); open(id); }; return b; }));
}
function find(text) {
  stop(); const w = text.trim().toLowerCase(); if (!w) return;
  const got = [...(words.get(w) ?? [])].sort((a, b) => b[1] - a[1]).slice(0, 12);
  if (!got.length) { $('#name').replaceChildren('“', make('b', '', w), '” isn’t in these examples. Try a story word, like rabbit, castle or angry.'); return; }
  open(got[0][0], { tabs: [...got.map(([id, v]) => [id, label(by.get(id)), v.toFixed(1)]), ...PICKED.filter(p => !got.some(g => g[0] === p[0]))] });
  $('#name').replaceChildren('“', make('b', '', w), `” switches on ${got.length === 12 ? 'at least 12' : got.length} of these. Strongest: `, make('b', '', '#' + now));
}
function stop() { playing = false; clearTimeout(timer); $('#reader').classList.remove('play'); }
function tick() { clearTimeout(timer); if (!playing) return; timer = setTimeout(() => { if (!playing) return; if (!document.hidden && seen) { const i = PICKED.findIndex(p => p[0] === now); open(PICKED[(i + 1) % PICKED.length][0]); } tick(); }, 6000); }
let seen = false;

/* the map */
const cv = $('#dots'), cx = cv.getContext('2d'); let pts = [], hot = null;
function plot() {
  const w = cv.clientWidth, h = cv.clientHeight, k = Math.min(2, (devicePixelRatio || 1) * (cv.currentCSSZoom || 1)); cv.width = w * k; cv.height = h * k; cx.setTransform(k, 0, 0, k, 0, 0);
  const lx = f => Math.log(f.density), ly = f => Math.log(f.max), xs = feats.map(lx), ys = feats.map(ly), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  pts = feats.map(f => ({ f, x: 16 + (lx(f) - x0) / (x1 - x0) * (w - 32), y: h - 40 - (ly(f) - y0) / (y1 - y0) * (h - 64) })); mark();
}
function mark() {
  if (!pts.length) return; cx.clearRect(0, 0, cv.clientWidth, cv.clientHeight);
  for (const p of pts) { cx.beginPath(); cx.arc(p.x, p.y, 5, 0, 7); cx.fillStyle = '#d6195b59'; cx.fill(); }
  for (const p of pts) if (p.f.id === now || p === hot) { cx.beginPath(); cx.arc(p.x, p.y, 9, 0, 7); cx.fillStyle = p === hot ? '#1f0d15' : '#d6195b'; cx.fill(); cx.lineWidth = 3; cx.strokeStyle = '#fff'; cx.stroke(); }
}
const near = e => { const b = cv.getBoundingClientRect(), k = b.width / cv.clientWidth || 1, x = (e.clientX - b.left) / k, y = (e.clientY - b.top) / k; let best = null, d = 26 * 26; for (const p of pts) { const q = (p.x - x) ** 2 + (p.y - y) ** 2; if (q < d) { d = q; best = p; } } return best; };
cv.addEventListener('pointermove', e => { const p = near(e); if (p === hot) return; hot = p; mark(); const t = $('#tip'); t.hidden = !p; if (p) { t.textContent = label(p.f); const half = t.offsetWidth / 2, x = Math.max(half, Math.min(cv.clientWidth - half, p.x)); t.style.transform = `translate(${x - half}px,${p.y - 52}px)`; } });
cv.addEventListener('pointerleave', () => { hot = null; $('#tip').hidden = true; mark(); });
cv.addEventListener('click', e => { const p = near(e); if (!p) return; stop(); open(p.f.id, { tabs: [[p.f.id, label(p.f)], ...PICKED] }); $('#reader').scrollIntoView({ block: 'start', behavior: still ? 'auto' : 'smooth' }); });

/* the three runs */
function curves() {
  const W = 560, H = 250, R = 118, x = t => t / 10 * (W - R), y = v => 12 + (4.45 - v) / (4.45 - 2.55) * (H - 48), names = { tiny: ['0.3M', '#eba6bd'], small: ['0.7M', '#e2608d'], medium: ['2.4M', '#c3134f'] };
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', 'Validation loss falls to 3.09 for the 0.3 million parameter model, 2.86 for 0.7 million and 2.60 for 2.4 million.');
  svg.innerHTML = Object.entries(LOSS).map(([k, p]) => { p = p.filter(q => q[1] <= 5); const e = p.at(-1); return `<path d="M${p.map(q => `${x(q[0]).toFixed(1)} ${y(q[1]).toFixed(1)}`).join('L')}" stroke="${names[k][1]}"/><circle cx="${x(e[0])}" cy="${y(e[1])}" r="5.500" fill="${names[k][1]}"/><text x="${x(e[0]) + 14}" y="${y(e[1]) + 5}">${e[1].toFixed(2)} <tspan class="m">${names[k][0]}</tspan></text>`; }).join('') + `<text class="m" x="0" y="${H - 2}">0 tokens</text><text class="m" x="${W - R}" y="${H - 2}" text-anchor="end">10 million</text>`;
  $('#loss').append(svg); if (!still) { const ps = svg.querySelectorAll('path'), rest = svg.querySelectorAll('circle,text:not(.m)'); animate(ps, { pathLength: 0 }, { duration: 0 }); animate(rest, { opacity: 0 }, { duration: 0 }); inView(svg, () => { animate(ps, { pathLength: [0, 1] }, { duration: 1.5, delay: stagger(.15), ease: EASE }); animate(rest, { opacity: [0, 1] }, { duration: .4, delay: 1.1 }); }, { amount: .5 }); }
}
const cells = Array.from({ length: 240 }, () => make('i')); $('#cells').append(...cells);
const order = cells.map((_, i) => i).sort((a, b) => (Math.sin(a * 12.9898 + 4) * 43758.5453 % 1 + 1) % 1 - (Math.sin(b * 12.9898 + 4) * 43758.5453 % 1 + 1) % 1);
function strict() { const [, on, kept] = SWEEP[$('#strict').value], n = Math.round(on); order.forEach((c, i) => cells[c].classList.toggle('on', i < n)); $('#trade').replaceChildren(make('b', '', `${n} switches on per word.`), kept < 0 ? ' Too strict. It does worse than guessing the average.' : ` It keeps ${Math.round(kept)}% of what the layer holds.`); }
$('#strict').oninput = strict;

$('#rows').addEventListener('click', e => { const b = e.target.closest('button'); if (b?.dataset.w) { $('#q').value = b.dataset.w; find(b.dataset.w); } });
$('#find').onsubmit = e => { e.preventDefault(); find($('#q').value); };
$('#next').onclick = () => { stop(); const i = feats.findIndex(f => f.id === now), f = feats[(i + 37) % feats.length]; open(f.id, { tabs: [[f.id, label(f)], ...PICKED] }); };
$('#reader').addEventListener('pointerdown', stop); $('#reader').addEventListener('focusin', stop);
$('#copy').onclick = async () => { const b = $('#copy'); try { await navigator.clipboard.writeText($('#code').textContent); b.textContent = 'Copied'; } catch { getSelection().selectAllChildren($('#code')); b.textContent = 'Selected'; } setTimeout(() => { b.textContent = 'Copy'; }, 1600); };

reveal(); curves(); strict();
try {
  const r = await fetch('features.json'); if (!r.ok) throw Error(r.status);
  feats = (await r.json()).features; by = new Map(feats.map(f => [f.id, f]));
  for (const f of feats) for (const e of f.examples) e.t.forEach((t, i) => { const v = e.v[i], w = plain(t); if (v > .5 && w) { let m = words.get(w); if (!m) words.set(w, m = new Map()); if (v > (m.get(f.id) ?? 0)) m.set(f.id, v); } });
  drawTabs(PICKED); open(PICKED[0][0], { quiet: true }); new ResizeObserver(plot).observe(cv);
  new IntersectionObserver(([e]) => { seen = e.isIntersecting; }, { threshold: .3 }).observe($('#reader'));
  if (playing) { $('#reader').classList.add('play'); tick(); }
} catch (e) { $('#name').textContent = 'The examples didn’t load. Serve this folder over HTTP and reload.'; console.error(e); }
