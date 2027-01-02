// Page motion, on Motion (motion.dev). Everything is visible without this file; it only adds the arrival.
import { animate, inView, scroll, stagger } from './motion.js';

export const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const EASE = [.22, 1, .36, 1];
const below = el => el.getBoundingClientRect().top > innerHeight * .92;

/** Switches the words on one at a time, the way a switch in the model lights up the words it knows. */
function headline(el, delay = 0) {
  const words = [];
  const walk = node => [...node.childNodes].forEach(n => {
    if (n.nodeType === 3) { const f = document.createDocumentFragment(); n.data.split(/(\s+)/).forEach(t => { if (!t.trim()) { if (t) f.append(' '); return; } const s = document.createElement('span'); s.className = 'w'; s.style.display = 'inline-block'; s.textContent = t; words.push(s); f.append(s); }); n.replaceWith(f); }
    else if (n.nodeType === 1 && n.tagName !== 'BR') walk(n);
  });
  walk(el);
  words.forEach((w, i) => { w.style.borderRadius = '.16em'; animate(w, { opacity: [.14, 1, 1], backgroundColor: ['#d6195b00', '#d6195b', '#d6195b00'], color: ['', '#fff', getComputedStyle(w).color] }, { duration: .85, delay: delay + i * .13, times: [0, .3, 1], ease: 'easeOut' }).finished.then(() => { w.style.color = w.style.backgroundColor = ''; }); });
}

export function reveal() {
  if (still) return;
  const h1 = document.querySelector('h1'); if (h1) headline(h1);
  const first = document.querySelectorAll('[data-first]'); if (first.length) animate(first, { opacity: [0, 1], y: [18, 0] }, { duration: .8, delay: stagger(.09, { startDelay: .35 }), ease: EASE });
  document.querySelectorAll('h2').forEach(h => { if (below(h)) { h.style.opacity = 0; inView(h, () => { h.style.opacity = 1; headline(h); }, { margin: '0px 0px -12% 0px' }); } });
  document.querySelectorAll('[data-group]').forEach(g => { const kids = [...g.children]; if (!below(g)) return; kids.forEach(k => { k.style.opacity = 0; }); inView(g, () => { animate(kids, { opacity: [0, 1], y: [44, 0] }, { duration: .9, delay: stagger(.1), ease: EASE }); }, { margin: '0px 0px -12% 0px' }); });

  // The picture drifts inside its frame, and the window tips upright as it is scrolled into view.
  document.querySelectorAll('[data-frame]').forEach(f => {
    const pic = f.querySelector('[data-pic]'), win = f.querySelector('[data-win]');
    if (pic) scroll(animate(pic, { y: ['-5%', '5%'], scale: [1.14, 1.06] }, { ease: 'linear' }), { target: f, offset: ['start end', 'end start'] });
    if (win) { animate(win, { opacity: [0, 1], y: [120, 0] }, { duration: 1.2, delay: .45, ease: EASE }); scroll(animate(win.firstElementChild, { rotateX: [16, 0], scale: [.95, 1] }, { ease: 'linear' }), { target: f, offset: ['start end', 'start 12%'] }); }
  });
}
export { animate, inView, scroll, stagger };
