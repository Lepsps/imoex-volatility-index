import {parseHTML} from 'linkedom';
import {setTimeout as delay} from 'node:timers/promises';
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {fixture} from './fixture.mjs';
const {window, document} = parseHTML(readFileSync('ui/dist/index.html', 'utf8'));
Object.assign(globalThis, {
  window,
  document,
  HTMLElement: window.HTMLElement,
  Node: window.Node,
  MutationObserver: window.MutationObserver,
  location: new URL('https://localhost/'),
  requestAnimationFrame: (cb) => setTimeout(cb, 5),
  cancelAnimationFrame: clearTimeout,
  matchMedia: () => ({matches: false, addEventListener() {}, removeEventListener() {}}),
  getComputedStyle: () => ({
    getPropertyValue() {
      return '';
    },
  }),
  fetch: async () => ({ok: true, json: async () => fixture}),
});
window.ResizeObserver = globalThis.ResizeObserver = class {
  observe() {}
  disconnect() {}
  unobserve() {}
};
window.HTMLIFrameElement ??= class {};
await import('../../ui/dist/component.js');
const q = (s) => document.querySelector(s);
const text = (s) => q(s)?.textContent || '';
async function until(test) {
  for (let i = 0; i < 80; i++) {
    if (test()) return;
    await delay(10);
  }
  assert.fail('Не дождались ' + test);
}
await until(() => q('.forecast-number'));
assert.equal(text('.forecast-number'), '1,18%');
assert.match(text('.direction-panel'), /58%/);
assert.match(text('.direction-panel'), /34%/);
assert.match(text('.direction-panel'), /менее 0,1%/);
function tab(name) {
  q('[aria-controls="' + name + '-panel"]').click();
}
tab('test');
await until(() => text('.report-details').includes('1,80%'));
assert.equal(document.querySelectorAll('#test-panel optgroup option').length, 479);
assert.match(text('.report-details'), /1,23%.*1,33%.*1,80%.*0,10/);
tab('published');
await until(() => q('#published-panel .report-details'));
assert.match(text('#published-panel .report-details'), /0 из 5/);
const sel = q('#published-panel .version-choice');
Object.defineProperty(sel, 'value', {value: '9'.repeat(16), configurable: true});
sel.dispatchEvent(new window.Event('change', {bubbles: true}));
await until(() => text('#published-panel').includes('нет прогноза'));
assert.equal(q('.journal-summary'), null);
tab('about');
await until(() => !q('#about-panel').hidden);
tab('published');
await until(() => text('#published-panel').includes('нет прогноза'));
function choice(label) {
  const el = [...document.querySelectorAll('.range-controls button')].find((x) => x.textContent === label);
  assert.ok(el, label);
  el.click();
}
tab('test');
await until(() => q('#test-panel .report-details'));
choice('Направление');
await until(() => text('.report-details').includes('-0,75%'));
assert.match(text('.test-metrics'), /Историческая частота/);
const event = q('.report-controls select');
Object.defineProperty(event, 'value', {value: 'p_down', configurable: true});
event.dispatchEvent(new window.Event('change', {bubbles: true}));
await until(() => text('.test-metrics').includes('вероятности снижения'));
assert.match(text('.test-metrics'), /0,3367/);
globalThis.fetch = async () => ({ok: false, status: 503});
q('.dashboard-header button').click();
await until(() => text('[role=alert]').includes('Показан прежний отчёт'));
globalThis.fetch = async () => ({
  ok: true,
  json: async () => ({
    ...fixture,
    direction: null,
    direction_history: [],
    direction_status: 'unavailable',
    data: {...fixture.data, status: 'cache'},
  }),
});
q('.dashboard-header button').click();
await until(() => text('.source-state').includes('Сохранённые данные'));
assert.equal(q('.direction-panel'), null);
assert.match(text('.source-note'), /направления пока недоступен/);
assert.match(text('.report-details'), /1,80%/);
console.log('DOM: текущий прогноз, пороги, 479 дат, сводка, смена версии — OK');
process.exit(0);
