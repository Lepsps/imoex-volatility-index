// Adapted from the Astryx Dashboard template (Meta Platforms, Inc. and affiliates, MIT).
import React, {useEffect, useState} from 'react';
import {Button} from '@astryxdesign/core/Button';
import {Layout, LayoutContent} from '@astryxdesign/core/Layout';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {Tab, TabList} from '@astryxdesign/core/TabList';
import {
  DirectionPanel,
  Thresholds,
  ProbabilityMetrics,
  oddsLabels,
  type Direction,
  type Outcome,
} from './direction';
import {HistoryChart} from './history-chart';
import {day, number, percent, timestamp} from './format';

export type HistoryPoint = {
  outcome?: Outcome;
  method?: string;
  model_version?: string;
  published_at_utc?: string;
  evaluation_status?: Outcome['evaluation_status'];
  completed?: number;
  as_of_date: string;
  target_end: string | null;
  prediction_pct: number;
  target_pct: number | null;
  baseline_pct: number;
};

type PublishedPoint = HistoryPoint & {
  model_version: string;
  published_at_utc: string;
  completed: number;
  target_start: string | null;
  evaluation_status: 'pending' | 'on_time' | 'late' | 'unknown';
};

const evaluationLabels: Record<PublishedPoint['evaluation_status'], string> = {
  pending: 'Ожидает факта',
  on_time: 'Опубликован вовремя',
  late: 'Опубликован с опозданием',
  unknown: 'Своевременность публикации неизвестна',
};

type Metric = {method: string; rows: number; mae_pp: number; bias_pp: number};
type DashboardData = {
  direction?: Direction | null;
  direction_status?: 'experimental' | 'unavailable' | 'insufficient_history' | 'ready';
  direction_history?: Outcome[];
  direction_published?: Outcome[];
  forecast: {
    as_of_date: string;
    prediction_pct: number;
    baseline_pct: number;
    historical_percentile: number | null;
  } | null;
  data: {
    status: 'iss' | 'cache' | 'snapshot';
    latest_date: string | null;
    updated_at: string | null;
  };
  offline: boolean;
  problem: string | null;
  refresh_in_progress: boolean;
  refresh_retry_after_seconds: number | null;
  model_version: string;
  method: string;
  history: HistoryPoint[];
  published: PublishedPoint[];
  metrics: Metric[];
  metrics_cohort: 'common_ohlc' | 'total';
};

const methods: Record<string, string> = {
  ridge: 'Ridge',
  boost: 'Бустинг',
  logistic: 'Логистическая регрессия',
  boost_close: 'Бустинг по закрытиям',
  boost_ohlc: 'Бустинг по OHLC',
  rms_5: 'Ориентир за 5 сессий',
  rms_20: 'Ориентир за 20 сессий',
};

const sources = {
  iss: {label: 'Данные проверены по ISS', variant: 'success'},
  cache: {label: 'Сохранённые данные', variant: 'warning'},
  snapshot: {label: 'Снимок истории', variant: 'neutral'},
} as const;

function Overview({payload, waiting}: {payload: DashboardData; waiting: boolean}) {
  const {forecast, data, offline, problem} = payload;
  const percentile = forecast?.historical_percentile;
  const close = forecast?.as_of_date ?? data.latest_date;
  const source = sources[data.status];
  return (
    <aside className="forecast-panel" aria-labelledby="forecast-title">
      <header className="forecast-lead">
        <h2 id="forecast-title">{payload.direction ? 'Волатильность' : 'Текущий прогноз'}</h2>
        <p className="forecast-number">
          {forecast ? (
            <>
              {number(forecast.prediction_pct)}
              <small>%</small>
            </>
          ) : (
            '—'
          )}
        </p>
        <p className="forecast-unit">Ожидаемый масштаб колебаний за сессию</p>
        {close && (
          <p className="forecast-date">
            По закрытию <time dateTime={close}>{day(close)}</time>
          </p>
        )}
      </header>
      <section className="forecast-context" aria-label="Исторические ориентиры">
        <article className="context-row">
          <h3>Пять предыдущих сессий</h3>
          <strong>{percent(forecast?.baseline_pct)}</strong>
          <p>Волатильность за прошедший период</p>
        </article>
        <article className="context-row">
          <h3>Положение в истории</h3>
          <strong>{percent(percentile, 0)}</strong>
          <p>Доля прошлых периодов с меньшей волатильностью</p>
          {percentile != null && (
            <meter
              min={0}
              max={100}
              value={percentile}
              aria-label="Доля прошлых периодов с меньшей волатильностью"
            />
          )}
        </article>
      </section>
      <footer className="source-note" role="status">
        <p className="source-state">
          <StatusDot label={source.label} variant={source.variant} />
          {source.label}
        </p>
        {data.updated_at && (
          <p>
            Последняя успешная проверка{' '}
            <time dateTime={data.updated_at}>{timestamp(data.updated_at)} МСК</time>
          </p>
        )}
        {offline && <p>Автономный режим</p>}
        {payload.refresh_in_progress ? (
          <p>На момент запроса уже шла проверка ISS. Показаны сохранённые данные.</p>
        ) : (
          waiting && <p>Повторная проверка доступна через несколько секунд.</p>
        )}
        {!offline && data.status === 'iss' && !payload.refresh_in_progress && !waiting && (
          <p>При открытии отчёта сохранённые данные проверяются по ISS с интервалом пять минут.</p>
        )}
        {payload.direction_status === 'unavailable' && <p>Прогноз направления пока недоступен.</p>}
        {payload.direction_status === 'insufficient_history' && (
          <p>Для оценки направления пока мало закрытий.</p>
        )}
        {problem && <p className="source-problem">{problem}</p>}
      </footer>
    </aside>
  );
}

type FilterState = {version?: string; date?: string; period?: number; event?: 'p_up' | 'p_down'};
function ReportDates({
  rows,
  publications,
  active,
  odds,
  filters,
  update,
}: {
  filters: FilterState;
  update: (change: FilterState) => void;
  rows: HistoryPoint[];
  publications: boolean;
  active?: string;
  odds: boolean;
}) {
  const versions = [...new Set(rows.map((r) => r.model_version).filter((v): v is string => !!v))];
  const {version: chosenVersion = '', date: chosenDate = '', period = 0, event = 'p_up'} = filters;
  const setDate = (date: string) => update({date});
  const setVersion = (version: string) => update({version});
  const setPeriod = (period: number) => update({period});
  const setEvent = (event: 'p_up' | 'p_down') => update({event});
  if (!rows.length)
    return (
      <p className="empty">
        {publications ? 'Опубликованных прогнозов пока нет.' : 'Нет данных исторической проверки.'}
      </p>
    );
  const version = versions.includes(chosenVersion)
    ? chosenVersion
    : active && versions.includes(active)
      ? active
      : rows.at(-1)?.model_version;
  const source = rows.filter((r) => !publications || r.model_version === version);
  const latest = source.at(-1)!.as_of_date;
  const since = new Date(latest);
  const lastDay = since.getUTCDate();
  since.setUTCDate(1);
  since.setUTCMonth(since.getUTCMonth() - period);
  const endOfMonth = new Date(Date.UTC(since.getUTCFullYear(), since.getUTCMonth() + 1, 0));
  since.setUTCDate(Math.min(lastDay, endOfMonth.getUTCDate()));
  const points = source.filter((r) => !period || r.as_of_date >= since.toISOString().slice(0, 10));
  const current = chosenDate || latest;
  const at = points.findIndex((row) => row.as_of_date === current);
  const selected = points[at];
  const closest = points.reduce((a, b) =>
    Math.abs(Date.parse(b.as_of_date) - Date.parse(current)) <
    Math.abs(Date.parse(a.as_of_date) - Date.parse(current))
      ? b
      : a,
  );
  const byMonth = new Map<string, HistoryPoint[]>();
  for (const row of points.slice().reverse()) {
    const month = row.as_of_date.slice(0, 7);
    if (!byMonth.has(month)) byMonth.set(month, []);
    byMonth.get(month)!.push(row);
  }
  const timed = source.filter((p) => p.evaluation_status === 'on_time' && p.target_pct != null);
  const mae = (field: 'prediction_pct' | 'baseline_pct') =>
    number(timed.reduce((total, p) => total + Math.abs(p.target_pct! - p[field]), 0) / timed.length, 3);
  const outcome = selected?.outcome;
  const labels = outcome ? oddsLabels(outcome) : [];
  const actual = selected?.target_pct;
  return (
    <>
      {publications && (
        <section className="report-controls">
          <label>
            Версия модели
            <select
              className="version-choice"
              value={version}
              onChange={(e) => {
                setDate(current);
                setVersion(e.target.value);
                setPeriod(0);
              }}
            >
              {versions.map((v) => {
                const part = rows.filter((r) => r.model_version === v);
                return (
                  <option key={v} value={v}>
                    {methods[part[0].method ?? ''] ?? (odds ? 'Направление' : 'Волатильность')} ·{' '}
                    {v === active ? 'Активная · ' : ''}
                    {day(part.at(-1)!.as_of_date)} · с фактом {part.filter((r) => r.target_end).length} из{' '}
                    {part.length} · {v}
                  </option>
                );
              })}
            </select>
          </label>
          <details className="all-dates">
            <summary>Все публикации ({rows.length})</summary>
            <ol>
              {rows
                .slice()
                .reverse()
                .map((r) => (
                  <li key={r.model_version + r.as_of_date}>
                    <button
                      onClick={() => {
                        setDate(r.as_of_date);
                        setVersion(r.model_version!);
                        setPeriod(0);
                      }}
                    >
                      {day(r.as_of_date)} · {r.evaluation_status && evaluationLabels[r.evaluation_status]} ·{' '}
                      {r.model_version}
                    </button>
                  </li>
                ))}
            </ol>
          </details>
        </section>
      )}
      <section className="range-controls" aria-label="Период графика">
        {[
          [1, '1 мес.'],
          [3, '3 мес.'],
          [6, '6 мес.'],
          [12, 'Год'],
          [0, 'Всё'],
        ].map(([n, label]) => (
          <button
            key={n}
            aria-pressed={period === n}
            onClick={() => {
              setPeriod(Number(n));
              setDate(latest);
            }}
          >
            {label}
          </button>
        ))}
        <button
          onClick={() => {
            setPeriod(0);
            setDate(latest);
            window.dispatchEvent(new Event('imoex-reset'));
          }}
        >
          Сбросить масштаб
        </button>
      </section>
      <section className="report-controls" aria-label="Фильтры истории">
        {odds && (
          <label>
            Вероятность
            <select value={event} onChange={(e) => setEvent(e.target.value as typeof event)}>
              <option value="p_up">Рост</option>
              <option value="p_down">Снижение</option>
            </select>
          </label>
        )}
        <label>
          Дата прогноза
          <select value={selected ? current : ''} onChange={(e) => setDate(e.target.value)}>
            {!selected && (
              <option value="" disabled>
                Нет данных
              </option>
            )}
            {[...byMonth].map(([month, dates]) => (
              <optgroup key={month} label={month.split('-').reverse().join('.')}>
                {dates.map((r) => (
                  <option key={r.as_of_date} value={r.as_of_date}>
                    {day(r.as_of_date)}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
        <label>
          Календарь
          <input type="date" value={current} onChange={(e) => setDate(e.target.value)} />
        </label>
        <Button
          label="Назад"
          variant="ghost"
          isDisabled={at <= 0}
          onClick={() => setDate(points[at - 1].as_of_date)}
        />
        <Button
          label="Вперёд"
          variant="ghost"
          isDisabled={at < 0 || at === points.length - 1}
          onClick={() => setDate(points[at + 1].as_of_date)}
        />
      </section>
      {!selected ? (
        <section role="status" className="missing-day">
          <p>За {day(current)} здесь нет прогноза.</p>
          <Button
            label={'Перейти к ' + day(closest.as_of_date)}
            onClick={() => setDate(closest.as_of_date)}
          />
        </section>
      ) : (
        <>
          <HistoryChart
            rows={points}
            selected={current}
            onSelect={setDate}
            event={odds ? event : undefined}
          />
          <section className="report-details" aria-label="Результат выбранного прогноза" aria-live="polite">
            {outcome ? (
              <>
                <section className="detail-grid">
                  <dl>
                    <dt>Рост</dt>
                    <dd>{labels[0]}</dd>
                  </dl>
                  <dl>
                    <dt>Снижение</dt>
                    <dd>{labels[1]}</dd>
                  </dl>
                  <dl>
                    <dt>Равенство</dt>
                    <dd>{labels[2]}</dd>
                  </dl>
                  <dl>
                    <dt>За пять сессий</dt>
                    <dd>
                      {outcome.actual_return_pct == null
                        ? 'Ожидает'
                        : (outcome.actual_return_pct > 0 ? '+' : '') + percent(outcome.actual_return_pct)}
                    </dd>
                  </dl>
                </section>
                <Thresholds point={outcome} />
                {outcome.actual_return_pct != null && (
                  <p>
                    Факт ·{' '}
                    {outcome.actual_return_pct > 0
                      ? 'рост'
                      : outcome.actual_return_pct < 0
                        ? 'снижение'
                        : 'без изменения'}
                  </p>
                )}
              </>
            ) : (
              <section className="detail-grid">
                <dl>
                  <dt>Прогноз</dt>
                  <dd>{percent(selected.prediction_pct)}</dd>
                </dl>
                <dl>
                  <dt>Факт</dt>
                  <dd>{actual == null ? 'Ожидает' : percent(actual)}</dd>
                </dl>
                <dl>
                  <dt>Ориентир за 5 сессий</dt>
                  <dd>{percent(selected.baseline_pct)}</dd>
                </dl>
                <dl>
                  <dt>Абсолютная ошибка</dt>
                  <dd>
                    {actual == null ? '—' : number(Math.abs(actual - selected.prediction_pct)) + ' п. п.'}
                  </dd>
                </dl>
              </section>
            )}
            <p className="muted">
              {selected.target_end
                ? 'Пятое закрытие ' + day(selected.target_end)
                : 'Получено ' + selected.completed + ' из 5 следующих закрытий'}
            </p>
            {selected.published_at_utc && (
              <p className="muted">
                {evaluationLabels[selected.evaluation_status!]} · {timestamp(selected.published_at_utc)} МСК ·
                Версия {selected.model_version}
              </p>
            )}
          </section>
        </>
      )}
      {selected &&
        (odds ? (
          <ProbabilityMetrics event={event} rows={source.map((r) => r.outcome!)} />
        ) : (
          publications && (
            <p className="journal-summary">
              {timed.length ? (
                <>
                  Своевременных прогнозов с фактом {timed.length} · MAE модели {mae('prediction_pct')} п. п. ·
                  MAE ориентира {mae('baseline_pct')} п. п.
                </>
              ) : (
                'Нет завершённых своевременных прогнозов для оценки ошибки.'
              )}
            </p>
          )
        ))}
    </>
  );
}

function TestMetrics({payload}: {payload: DashboardData}) {
  if (!payload.metrics.length) return null;
  return (
    <details className="test-metrics">
      <summary>Точность методов на тесте</summary>
      <p className="muted">
        MAE показывает, на сколько процентных пунктов прогнозы в среднем расходятся с фактом. Чем меньше MAE,
        тем точнее метод. Отрицательное смещение означает, что метод в среднем занижает волатильность,
        положительное — завышает.
      </p>
      {payload.method === 'ridge' && (
        <p>
          На валидации разница MAE с бустингом уложилась в допуск 0,01 п. п. Выбрана более простая Ridge.
          Здесь показан результат последующей проверки.
        </p>
      )}
      {payload.metrics_cohort === 'common_ohlc' && (
        <p className="muted">Методы сравниваются на одних и тех же датах с полными данными OHLC.</p>
      )}
      <section className="table-scroll" tabIndex={0} aria-label="Таблица точности">
        <table>
          <thead>
            <tr>
              <th scope="col">Метод</th>
              <th scope="col">Дат</th>
              <th scope="col">MAE, п. п.</th>
              <th scope="col">Смещение, п. п.</th>
            </tr>
          </thead>
          <tbody>
            {payload.metrics.map((metric) => (
              <tr key={metric.method}>
                <th scope="row">
                  {methods[metric.method] ?? metric.method}
                  {metric.method === payload.method ? ' · активная' : ''}
                </th>
                <td>{metric.rows}</td>
                <td>{number(metric.mae_pp, 3)}</td>
                <td>{number(metric.bias_pp, 3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </details>
  );
}

function Report({payload}: {payload: DashboardData}) {
  const [view, setView] = useState('about');
  const [task, setTask] = useState('volatility');
  const [filters, setFilters] = useState<Record<string, FilterState>>({});
  const context = view + task;
  function update(change: FilterState) {
    setFilters((previous) => ({...previous, [context]: {...previous[context], ...change}}));
  }
  const canShow = Boolean(
    payload.direction || payload.direction_history?.length || payload.direction_published?.length,
  );
  const odds = task === 'direction' && canShow;
  const publications = view === 'published';
  const outcomes = (publications ? payload.direction_published : payload.direction_history) ?? [];
  const rows: HistoryPoint[] = odds
    ? outcomes.map((outcome) => ({
        ...outcome,
        outcome,
        prediction_pct: outcome.p_up * 100,
        target_pct: null,
        baseline_pct: 0,
      }))
    : publications
      ? payload.published
      : payload.history;
  return (
    <section className="history" aria-labelledby="history-title">
      <article className="history-panel">
        <h2 id="history-title">История прогнозов</h2>
        <TabList
          role="tablist"
          aria-label="История прогнозов и пояснения"
          value={view}
          onChange={setView}
          size="sm"
          hasDivider
        >
          <Tab value="about" label="О прогнозе" panelId="about-panel" />
          <Tab value="published" label="Публикации" panelId="published-panel" />
          <Tab value="test" label="Тест модели" panelId="test-panel" />
        </TabList>
        <section
          className="history-content"
          id="about-panel"
          role="tabpanel"
          aria-label="О прогнозе"
          tabIndex={0}
          hidden={view !== 'about'}
        >
          <article className="forecast-explainer">
            <h3>Как читать оценку</h3>
            <p>
              IMOEX отражает движение группы российских акций. Волатильность показывает масштаб колебаний
              индекса за одну сессию. Горизонт прогноза —{' '}
              <strong>пять следующих основных торговых сессий</strong>.
            </p>
            <p>
              Например, 1,2% за сессию описывает характерное дневное изменение. Рост и снижение одинаковой
              величины дают одинаковый вклад в волатильность.
            </p>
            {canShow && (
              <p>
                Направление сравнивает два закрытия. Например, рост с 100 до 102 означает +2% за весь период.
                Вероятность роста в 58% описывает шанс самого события. Это условный пример.
              </p>
            )}
            <details>
              <summary>Как устроен расчёт</summary>
              <p>
                После пятого закрытия берём пять изменений между соседними закрытиями в процентах, возводим их
                в квадрат, усредняем и извлекаем корень. Ориентир рассчитан так же за предыдущие пять сессий.
              </p>
              <p>
                Положение в истории 70% означает, что у 70% прошлых пятисессионных периодов волатильность была
                ниже текущего прогноза.
              </p>
              <p>
                Модель {methods[payload.method] ?? payload.method} использует завершённые сессии. Для Ridge
                берём величину последнего изменения и волатильность за 5 и 22 сессии. Параметры выбирались на
                2024 годе, контроль начался в 2025 году.
              </p>
              <p>
                ISS передаёт основные закрытия Мосбиржи. При сбое источника сервис использует сохранённый ряд.
              </p>
            </details>
          </article>
        </section>
        {['published', 'test'].map((id) => (
          <section
            key={id}
            id={id + '-panel'}
            role="tabpanel"
            aria-label={id === 'published' ? 'Публикации' : 'Тест модели'}
            className="history-content"
            hidden={view !== id}
          >
            {view === id && (
              <>
                {canShow && (
                  <section className="range-controls" aria-label="Вид прогноза">
                    <button aria-pressed={!odds} onClick={() => setTask('volatility')}>
                      Волатильность
                    </button>
                    <button aria-pressed={odds} onClick={() => setTask('direction')}>
                      Направление
                    </button>
                  </section>
                )}
                <p className="muted">
                  {publications
                    ? 'Оценки, сохранённые при публикации.'
                    : 'Историческая проверка на отложенных датах.'}{' '}
                  Выберите дату или точку графика.
                </p>
                <details className="forecast-explainer">
                  <summary>Как читать график</summary>
                  <p>
                    {odds
                      ? 'Линия показывает вероятность выбранного события. Точка на 100% означает, что событие произошло, на 0% — не произошло. Изменение цены указано под графиком.'
                      : 'Пунктир показывает прогноз в процентах за сессию, сплошная линия — факт. Нажмите «Ориентир» в легенде, чтобы увидеть предыдущие пять сессий.'}
                  </p>
                  <p>
                    Дата прогноза — исходное закрытие. Факт появляется после пятой сессии. Для оценки
                    опубликованных прогнозов учитываем записи, сохранённые до даты первой целевой сессии.
                  </p>
                </details>
                <ReportDates
                  filters={filters[context] ?? {}}
                  update={update}
                  key={task}
                  rows={rows}
                  publications={publications}
                  active={odds ? payload.direction?.model_version : payload.model_version}
                  odds={odds}
                />
                {!publications && !odds && <TestMetrics payload={payload} />}
              </>
            )}
          </section>
        ))}
      </article>
    </section>
  );
}

async function requestDashboard(refresh: boolean, signal?: AbortSignal): Promise<DashboardData> {
  const response = await fetch(refresh ? '/api/refresh' : '/api/dashboard', {
    method: refresh ? 'POST' : 'GET',
    signal,
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

export default function Dashboard() {
  const [payload, setPayload] = useState<DashboardData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);
  const [waiting, setWaiting] = useState(false);

  async function load(refresh: boolean, signal?: AbortSignal) {
    setLoading(true);
    setError(false);
    try {
      const next = await requestDashboard(refresh, signal);
      setPayload(next);
      setWaiting(Boolean(next.refresh_retry_after_seconds));
    } catch {
      if (!signal?.aborted) setError(true);
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }

  useEffect(() => {
    const controller = new AbortController();
    void load(false, controller.signal);
    return () => controller.abort();
  }, []);
  useEffect(() => {
    const seconds = payload?.refresh_retry_after_seconds;
    if (!seconds) return;
    const timer = window.setTimeout(() => setWaiting(false), seconds * 1000);
    return () => window.clearTimeout(timer);
  }, [payload]);

  return (
    <Layout
      height="auto"
      content={
        <LayoutContent padding={0} isScrollable={false}>
          <section className="dashboard-shell" aria-labelledby="dashboard-title">
            <header className="dashboard-masthead">
              <section className="report-content">
                <section className="dashboard-header" aria-label="Индекс и обновление данных">
                  <p className="market-name">
                    <strong>IMOEX</strong>
                    <small>Индекс МосБиржи</small>
                  </p>
                  <Button
                    label={error && !payload ? 'Повторить загрузку' : 'Обновить данные'}
                    variant="ghost"
                    size="lg"
                    isLoading={loading}
                    isDisabled={payload?.offline || waiting}
                    onClick={() => void load(Boolean(payload))}
                  />
                </section>
                <hgroup className="dashboard-title">
                  <h1 id="dashboard-title">
                    {payload?.direction ? 'Прогноз движения индекса МосБиржи' : 'Прогноз волатильности'}
                  </h1>
                  <p>
                    {payload?.direction
                      ? 'Данные на ' + day(payload.direction.as_of_date) + ' · Пять следующих торговых сессий'
                      : 'Оценка дневных колебаний на ближайшие пять торговых сессий'}
                  </p>
                </hgroup>
              </section>
            </header>
            <section className="report-content report-workspace">
              {error && (
                <p className="state-message" role="alert">
                  Не удалось получить данные.{' '}
                  {payload &&
                    'Показан прежний отчёт' +
                      (payload.data.updated_at ? ' от ' + timestamp(payload.data.updated_at) + ' МСК' : '') +
                      '. '}
                  Попробуйте повторить запрос.
                </p>
              )}
              {payload ? (
                <>
                  <section
                    className={payload.direction ? 'report-grid joint-report' : 'report-grid'}
                    aria-label="Прогноз и его история"
                  >
                    <Overview payload={payload} waiting={waiting} />
                    {payload.direction && (
                      <DirectionPanel
                        point={payload.direction}
                        experimental={payload.direction_status === 'experimental'}
                      />
                    )}
                    <Report payload={payload} />
                  </section>
                  <footer className="dashboard-footer">
                    <a href="https://www.moex.com/ru/indices">Данные Московской биржи</a>
                    <p>
                      {methods[payload.method] ?? payload.method} · Версия {payload.model_version}
                    </p>
                  </footer>
                </>
              ) : (
                loading && (
                  <p className="state-message" role="status">
                    Загружаем прогноз и историю…
                  </p>
                )
              )}
            </section>
          </section>
        </LayoutContent>
      }
    />
  );
}
