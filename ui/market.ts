import {createContext, useContext} from 'react';
import {oddsLabels, type Direction} from './direction';
import type {DashboardData} from './dashboard';

type Quote = {
  date: string;
  sessions: string[];
  open: number | null;
  high: number | null;
  low: number | null;
  close: number;
  previous: number | null;
  trailing: number | null;
  change: number | null;
};
export type MarketSnapshot = {
  today: string;
  expected_date: string | null;
  freshness: 'current' | 'stale' | 'awaiting_close' | 'unknown';
  quotes: Quote[];
  prior_volatility: number[];
};
export type Session = Quote & {
  volatility: number | null;
  baseline: number | null;
  percentile: number | null;
  density: number[];
  odds: Direction | null;
  actual: number | null;
  experimental: boolean;
};
export type Measure = 'close' | 'volatility' | 'up';
export const views = {overview: 'Обзор', terminal: 'Терминал', quality: 'Качество модели'} as const;
export type View = keyof typeof views;
export const tabs = {close: 'Индекс', volatility: 'Волатильность', up: 'Направление'} as const;
export const periods = ['1М', '3М', '6М', '1Г', 'Всё'];

export function marketData(data: DashboardData) {
  const {
    market,
    history,
    published,
    forecast,
    direction,
    direction_history = [],
    direction_published = [],
  } = data;
  const archive = new Map(history.map((p) => [p.as_of_date, p]));
  const outcomes = new Map(direction_history.map((p) => [p.as_of_date, p]));
  const saved = new Map(
    published.filter((p) => p.model_version === data.model_version).map((p) => [p.as_of_date, p]),
  );
  const version = direction?.model_version ?? direction_history[0]?.model_version;
  const directions = new Map(
    direction_published.filter((p) => p.model_version === version).map((p) => [p.as_of_date, p]),
  );
  const previous = market.prior_volatility.slice();
  const density = Array.from({length: 36}, () => 0);
  const bin = (v: number) => Math.min(35, Math.floor(v * 12));
  for (const value of previous) density[bin(value)]++;
  const rows = market.quotes.map((q, i): Session => {
    if (q.trailing !== null) {
      previous.push(q.trailing);
      density[bin(q.trailing)]++;
    }
    const current = i === market.quotes.length - 1;
    const past = saved.get(q.date) ?? archive.get(q.date);
    const vol = current ? forecast : past;
    const prediction = vol?.as_of_date === q.date ? vol.prediction_pct : null;
    const publication = current ? undefined : directions.get(q.date);
    const odds = current ? direction : (publication ?? outcomes.get(q.date));
    const percentile = current ? forecast?.historical_percentile : null;
    const end = market.quotes[i + 5];
    const realized = end && end.date === q.sessions[4] ? end.trailing : null;
    return {
      ...q,
      volatility: prediction,
      baseline: vol?.baseline_pct ?? q.trailing,
      percentile:
        percentile != null
          ? Math.round(percentile)
          : prediction === null || !previous.length
            ? null
            : Math.round(
                (100 * previous.reduce((count, n) => count + Number(n < prediction), 0)) / previous.length,
              ),
      density: density.slice(),
      odds: odds?.as_of_date === q.date ? odds : null,
      actual: realized,
      experimental: Boolean(odds && !publication && data.direction_experimental),
    };
  });
  return {
    rows,
    last: rows[rows.length - 1],
    lookup: new Map(rows.map((r, i) => [r.date, i])),
    data,
    version,
    hasDirection: rows.some((r) => r.odds),
  };
}
export type Market = ReturnType<typeof marketData>;
export const MarketContext = createContext<Market | null>(null);
export function useMarket() {
  const ctx = useContext(MarketContext);
  if (!ctx) throw new Error('Market data missing');
  return ctx;
}

const formatters = [0, 1, 2, 3, 4].map(
  (d) => new Intl.NumberFormat('ru-RU', {minimumFractionDigits: d, maximumFractionDigits: d}),
);
export const num = (v: number | null, d = 2) => (v === null ? '—' : formatters[d].format(v));
export const signed = (v: number, d = 2) => (v > 0 ? '+' : v < 0 ? '−' : '') + num(Math.abs(v), d);
export const pct = (v: number | null, d = 2) => (v === null ? '—' : num(v, d) + '%');
export const chance = (v: number) => (v > 0 && v < 0.001 ? 'менее 0,1%' : pct(v * 100, 1));
export const odds = (r: Session) => (r.odds ? oddsLabels(r.odds) : ['—', '—', '—']);
export const delta = (r: Session) => (r.previous === null ? null : 100 * (r.close / r.previous - 1));
export const months = ['янв', 'фев', 'мар', 'апр', 'мая', 'июн', 'июл', 'авг', 'сен', 'окт', 'ноя', 'дек'];
const genitive = [
  'января',
  'февраля',
  'марта',
  'апреля',
  'мая',
  'июня',
  'июля',
  'августа',
  'сентября',
  'октября',
  'ноября',
  'декабря',
];
export const names = [
  'Январь',
  'Февраль',
  'Март',
  'Апрель',
  'Май',
  'Июнь',
  'Июль',
  'Август',
  'Сентябрь',
  'Октябрь',
  'Ноябрь',
  'Декабрь',
];
export const weekdays = ['Вс', 'Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб'];
export const day = (date: string, long = false) => {
  const [y, m, d] = date.split('-').map(Number);
  return d + ' ' + (long ? genitive[m - 1] + ' ' + y : months[m - 1]);
};
export const duration = (r: Session) => {
  if (r.sessions.length !== 5) return 'Даты уточняются';
  const first = r.sessions[0],
    end = r.sessions[4];
  return (first.slice(0, 7) === end.slice(0, 7) ? Number(first.slice(-2)) : day(first)) + ' – ' + day(end);
};
export function windowOf(rows: Session[], period: string, end: Session) {
  const count = [1, 3, 6, 12][periods.indexOf(period)];
  const start = new Date(end.date);
  if (count) {
    const today = start.getUTCDate();
    start.setUTCDate(1);
    start.setUTCMonth(start.getUTCMonth() - count);
    const lastDay = new Date(Date.UTC(start.getUTCFullYear(), start.getUTCMonth() + 1, 0));
    start.setUTCDate(Math.min(today, lastDay.getUTCDate()));
  }
  const boundary = count ? start.toISOString().slice(0, 10) : rows[0].date;
  return rows.filter((r) => r.date >= boundary && r.date <= end.date);
}
export function csv(list: Session[]) {
  const header =
    'Дата;Открытие;Максимум;Минимум;Закрытие;Прогноз волатильности (%);Факт волатильности (%);Рост (%);Снижение (%);Без изменения (%);Пятое закрытие;Изменение (%);Статус направления';
  const lines = list.map((r) =>
    [
      r.date,
      r.open,
      r.high,
      r.low,
      r.close,
      r.volatility,
      r.actual,
      r.odds ? 100 * r.odds.p_up : null,
      r.odds ? 100 * r.odds.p_down : null,
      r.odds ? 100 * r.odds.p_flat : null,
      r.sessions[4],
      r.change,
      r.odds ? (r.experimental ? 'Эксперимент' : 'Модель') : null,
    ]
      .map((x) => (typeof x === 'number' ? String(+x.toFixed(5)).replace('.', ',') : x))
      .join(';'),
  );
  const link = document.createElement('a');
  link.href = URL.createObjectURL(
    new Blob(['\ufeff' + [header, ...lines].join('\r\n')], {type: 'text/csv;charset=utf-8'}),
  );
  link.download = 'IMOEX-' + list[0].date + '-' + list.at(-1)!.date + '.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
