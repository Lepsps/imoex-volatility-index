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
  location: new URL('https://localhost/?variant=A&date=2026-11-27'),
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
assert.match(text('.quote-value'), /2.380,00/);
assert.match(text('.date-choice'), /4 декабря 2026/);
assert.match(text('.freshness'), /11 декабря/);
assert.match(text('.horizon'), /7.*11 дек/);
assert.equal(text('.forecast-number'), '1,18%');
assert.match(text('.direction-panel'), /58%/);
assert.match(text('.direction-panel'), /Эксперимент/);
assert.match(text('.direction-panel'), /34%/);
assert.match(text('.direction-panel'), /менее 0,1%/);
const changeScreen = async (label, selector) => {
  [...document.querySelectorAll('.main-nav button')].find((b) => b.textContent === label).click();
  await until(() => q(selector));
};
await changeScreen('Терминал', '.terminal-grid');
assert.equal(q('.terminal-grid .plot-area svg').getAttribute('aria-valuemax'), '3');
await changeScreen('Качество модели', '.review-grid');
assert.match(text('.review-grid'), /Бустинг/);
await changeScreen('Обзор', '.daily');
assert.match(text('.asof'), /12 декабря 2026/);
const updated = {
  ...fixture,
  market: {
    ...fixture.market,
    freshness: 'current',
    quotes: [
      ...fixture.market.quotes,
      {
        ...fixture.market.quotes.at(-1),
        date: '2026-12-11',
        previous: 2380,
        close: 2390,
        sessions: ['2026-12-14', '2026-12-15', '2026-12-16', '2026-12-17', '2026-12-18'],
      },
    ],
  },
  data: {...fixture.data, latest_date: '2026-12-11'},
  direction: {...fixture.direction, as_of_date: '2026-12-11'},
  forecast: {...fixture.forecast, as_of_date: '2026-12-11', prediction_pct: 1.55},
};
globalThis.fetch = async (url, options) => {
  assert.equal(url, '/api/refresh');
  assert.equal(options.method, 'POST');
  return {ok: true, json: async () => updated};
};
q('.mast-tools .refresh').click();
await until(() => text('.date-choice').includes('11 декабря'));
assert.match(text('.quote-value'), /2.390,00/);
assert.match(text('.forecast-number'), /1,55%/);
assert.match(text('.horizon'), /14.*18 дек/);
assert.equal(q('.freshness'), null);
const historical = document.querySelectorAll('.history-table tbody button')[1];
historical.click();
await until(() => text('.date-choice').includes('4 декабря'));
assert.match(text('.horizon'), /Архив/);
q('.mast-tools .refresh').click();
await delay(60);
assert.match(text('.date-choice'), /4 декабря/);
q('.return-latest').click();
await until(() => text('.date-choice').includes('11 декабря'));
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

// A gap prevents a new calculation. The archive still contains both sources.
const gap = {
  ...fixture,
  direction: null,
  direction_status: 'insufficient_history',
  direction_published: [
    {
      ...fixture.direction,
      as_of_date: '2026-11-27',
      published_at_utc: '2026-11-27T18:00:00Z',
      completed: 5,
      target_end: '2026-12-04',
      actual_return_pct: 0.7,
      direction: 'up',
      evaluation_status: 'on_time',
    },
  ],
};
globalThis.fetch = async () => ({ok: true, json: async () => gap});
q('.mast-tools .refresh').click();
await until(() => text('.source-note').includes('не хватает непрерывной истории'));
assert.equal(q('.direction-panel'), null);
assert.match(text('#test-panel .muted'), /Эксперимент/);
const download = URL.createObjectURL;
let csv;
URL.createObjectURL = (blob) => {
  csv = blob.text();
  return download(blob);
};
q('[title="Скачать CSV"]').click();
URL.createObjectURL = download;
const exported = await csv;
assert.match(exported, /^2026-11-20;.*;Эксперимент$/m);
assert.match(exported, /^2026-11-27;.*;Модель$/m);
const sessions = document.querySelectorAll('.history-table tbody button');
assert.match(sessions[2].closest('tr').textContent, /Эксперимент/);
assert.doesNotMatch(sessions[1].closest('tr').textContent, /Эксперимент/);
sessions[2].click();
await until(() => text('.date-choice').includes('20 ноября'));
assert.match(text('.direction-panel'), /Эксперимент/);
const directionTab = [...document.querySelectorAll('.chart-head .indicators button')].find(
  (button) => button.textContent === 'Направление',
);
directionTab.click();
await until(() => text('.chart-summary').includes('Эксперимент'));
sessions[1].click();
await until(() => text('.date-choice').includes('27 ноября'));
assert.ok(q('.direction-panel'));
assert.doesNotMatch(text('.direction-panel'), /Эксперимент/);
assert.doesNotMatch(text('.chart-summary'), /Эксперимент/);
await changeScreen('Качество модели', '.review-grid');
assert.match(text('.model-page .indicators'), /Эксперимент/);
assert.match(text('.review-grid'), /Эксперимент/);
await changeScreen('Обзор', '.daily');
q('.return-latest').click();
await until(() => text('.date-choice').includes('4 декабря'));

globalThis.fetch = async () => ({ok: false, status: 503});
q('.mast-tools .refresh').click();
await until(() => text('[role=alert]').includes('Показан прежний отчёт'));
globalThis.fetch = async () => ({
  ok: true,
  json: async () => ({
    ...fixture,
    direction: null,
    direction_experimental: false,
    direction_history: [],
    direction_status: 'unavailable',
    data: {...fixture.data, status: 'cache'},
  }),
});
q('.mast-tools .refresh').click();
await until(() => text('.source-state').includes('Сохранённые данные'));
assert.equal(q('.direction-panel'), null);
assert.match(text('.source-note'), /направления пока недоступен/);
assert.match(text('.report-details'), /1,80%/);
console.log('DOM: прогноз, пороги, 479 дат, сводка, смена версии, маркировка и CSV — OK');
process.exit(0);
