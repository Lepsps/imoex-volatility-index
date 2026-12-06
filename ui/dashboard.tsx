// Adapted from the Astryx Dashboard template (Meta Platforms, Inc. and affiliates, MIT).
import React, {useEffect, useState} from 'react';
import {Button} from '@astryxdesign/core/Button';
import {Layout, LayoutContent} from '@astryxdesign/core/Layout';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {Tab, TabList} from '@astryxdesign/core/TabList';
import {HistoryChart} from './history-chart';
import {day, number, percent, timestamp} from './format';

export type HistoryPoint = {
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
        <h2 id="forecast-title">Текущий прогноз</h2>
        <p className="forecast-number">
          {forecast ? <>{number(forecast.prediction_pct)}<small>%</small></> : '—'}
        </p>
        <p className="forecast-unit">Ожидаемый масштаб колебаний за сессию</p>
        {close && <p className="forecast-date">По закрытию <time dateTime={close}>{day(close)}</time></p>}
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
          {percentile != null && <meter min={0} max={100} value={percentile} aria-label="Доля прошлых периодов с меньшей волатильностью" />}
        </article>
      </section>
      <footer className="source-note" role="status">
        <p className="source-state"><StatusDot label={source.label} variant={source.variant} />{source.label}</p>
        {data.updated_at && <p>Последняя успешная проверка <time dateTime={data.updated_at}>{timestamp(data.updated_at)} МСК</time></p>}
        {offline && <p>Автономный режим</p>}
        {payload.refresh_in_progress ? (
          <p>На момент запроса уже шла проверка ISS. Показаны сохранённые данные.</p>
        ) : waiting && <p>Повторная проверка доступна через несколько секунд.</p>}
        {!offline && data.status === 'iss' && !payload.refresh_in_progress && !waiting && (
          <p>При открытии отчёта сохранённые данные проверяются по ISS с интервалом пять минут.</p>
        )}
        {problem && <p className="source-problem">{problem}</p>}
      </footer>
    </aside>
  );
}

function ReportDates({rows, selection, setSelection, version, setVersion, versions}: {
  rows: HistoryPoint[];
  selection: string;
  setSelection: (date: string) => void;
  version?: string;
  setVersion?: (version: string) => void;
  versions?: string[];
}) {
  const selected = rows.find(row => row.as_of_date === selection) ?? rows.at(-1);
  if (!selected) return <p className="empty">Опубликованных прогнозов пока нет.</p>;
  const actual = selected.target_pct;
  const error = actual === null ? '—' : `${number(Math.abs(actual - selected.prediction_pct))} п. п.`;
  const published = 'published_at_utc' in selected ? selected as PublishedPoint : null;
  return (
    <>
      <section className="report-controls" aria-label="Фильтры истории">
        <label>Дата прогноза
          <select value={selected.as_of_date} onChange={event => setSelection(event.target.value)}>
            {rows.slice().reverse().map(row => <option key={row.as_of_date} value={row.as_of_date}>{day(row.as_of_date)}</option>)}
          </select>
        </label>
        {versions && versions.length > 1 && <label>Версия модели
          <select value={version} onChange={event => setVersion?.(event.target.value)}>
            {versions.map(item => <option key={item}>{item}</option>)}
          </select>
        </label>}
      </section>
      <HistoryChart rows={rows} selected={selected.as_of_date} onSelect={setSelection} />
      <section className="report-details" aria-label="Результат выбранного прогноза" aria-live="polite">
        <section className="detail-grid">
          <dl><dt>Прогноз</dt><dd>{percent(selected.prediction_pct)}</dd></dl>
          <dl><dt>Факт</dt><dd>{actual === null ? 'Ожидает' : percent(actual)}</dd></dl>
          <dl><dt>Абсолютная ошибка</dt><dd>{error}</dd></dl>
        </section>
        <p className="muted">
          {selected.target_end ? `Пятое закрытие ${day(selected.target_end)}` :
            published && `Получено ${published.completed} из 5 следующих закрытий`}
        </p>
        {published && <p className="muted">{evaluationLabels[published.evaluation_status]} · {timestamp(published.published_at_utc)} МСК · Версия {published.model_version}</p>}
      </section>
    </>
  );
}

function TestMetrics({payload}: {payload: DashboardData}) {
  if (!payload.metrics.length) return null;
  return (
    <details className="test-metrics">
      <summary>Точность методов на тесте</summary>
      <p className="muted">MAE показывает, на сколько процентных пунктов прогнозы в среднем расходятся с фактом. Чем меньше MAE, тем точнее метод. Отрицательное смещение означает, что метод в среднем занижает волатильность, положительное — завышает.</p>
      {payload.metrics_cohort === 'common_ohlc' && <p className="muted">Методы сравниваются на одних и тех же датах с полными данными OHLC.</p>}
      <section className="table-scroll" tabIndex={0} aria-label="Таблица точности">
        <table>
          <thead><tr><th scope="col">Метод</th><th scope="col">Дат</th><th scope="col">MAE, п. п.</th><th scope="col">Смещение, п. п.</th></tr></thead>
          <tbody>
            {payload.metrics.map(metric => <tr key={metric.method}>
              <th scope="row">{methods[metric.method] ?? metric.method}</th><td>{metric.rows}</td>
              <td>{number(metric.mae_pp, 3)}</td><td>{number(metric.bias_pp, 3)}</td>
            </tr>)}
          </tbody>
        </table>
      </section>
    </details>
  );
}

function Report({payload}: {payload: DashboardData}) {
  const [view, setView] = useState('about');
  const [selectedVersion, setVersion] = useState('');
  const [testDate, setTestDate] = useState('');
  const [publishedDate, setPublishedDate] = useState('');
  const versions = [...new Set(payload.published.map(point => point.model_version))].reverse();
  const version = versions.includes(selectedVersion) ? selectedVersion : versions[0];
  const published = payload.published.filter(point => point.model_version === version);
  const timely = published.filter(point => point.evaluation_status === 'on_time' && point.target_pct !== null);
  const mae = (field: 'prediction_pct' | 'baseline_pct') => number(timely.reduce(
    (sum, point) => sum + Math.abs(point.target_pct! - point[field]), 0) / timely.length, 3);
  return (
    <section className="history" aria-labelledby="history-title">
      <article className="history-panel">
        <h2 id="history-title">История прогнозов</h2>
        <TabList role="tablist" aria-label="История прогнозов и пояснения" value={view} onChange={setView} size="sm" hasDivider>
          <Tab value="about" label="О прогнозе" panelId="about-panel" />
          <Tab value="published" label="Публикации" panelId="published-panel" />
          <Tab value="test" label="Тест модели" panelId="test-panel" />
        </TabList>
        <section className="history-content" id="about-panel" role="tabpanel" aria-label="О прогнозе" hidden={view !== 'about'}>
          <article className="forecast-explainer">
            <h3>Что такое волатильность</h3>
            <p>IMOEX, или индекс МосБиржи, отражает движение группы российских акций. Волатильность показывает масштаб его колебаний. Рост и падение на один и тот же процент одинаково влияют на волатильность. Высокое значение помогает оценить, насколько сильно может меняться стоимость активов, связанных с индексом.</p>

            <h3>Что означает число в прогнозе</h3>
            <p>Прогноз охватывает <strong>пять следующих основных торговых сессий</strong>. Торговая сессия здесь — день, за который биржа публикует основное закрытие IMOEX. Оценка 1,2% означает, что характерный масштаб дневного изменения на этом отрезке составит около 1,2% за сессию. В отдельный день индекс может измениться слабее или сильнее этой оценки.</p>
            <p>Чтобы узнать фактическую волатильность, после пятого закрытия берём пять процентных изменений между соседними закрытиями, возводим их в квадрат, усредняем и извлекаем корень. Так более крупные движения вносят больший вклад.</p>
            <p>Ориентир за пять предыдущих сессий помогает сравнить прогноз с недавними колебаниями. Если «Положение в истории» равно 70%, то примерно у 70% прошлых пятисессионных периодов волатильность была ниже текущего прогноза.</p>

            <h3>Как обучали модель</h3>
            <p>Использовали официальные дневные данные МосБиржи по IMOEX. Для каждой даты рассчитали входные данные модели по уже завершившимся сессиям. Ответом для обучения стала фактическая волатильность следующих пяти сессий.</p>
            <p>Данные разделили по времени. На ранней истории обучили модели, на следующем отрезке выбрали модель, на более позднем измерили ошибку. Сравнили линейную регрессию Ridge и градиентный бустинг с простыми ориентирами за 5 и 20 сессий. Ridge использует модуль изменения за последнюю сессию и волатильность за 5 и 22 сессии. Активный метод — <strong>{methods[payload.method] ?? payload.method}</strong>.</p>

            <h3>Что происходит на сайте</h3>
            <p>Сервис проверяет новые закрытия через ISS, интерфейс данных МосБиржи. После получения нового закрытия он пересчитывает прогноз для следующих пяти сессий. При сбое источника использует сохранённые данные. Во вкладке «Публикации» открыт журнал выданных прогнозов, а «Тест модели» показывает проверку на исторических датах.</p>
          </article>
        </section>
        <section className="history-content" id="published-panel" role="tabpanel" aria-label="Публикации" hidden={view !== 'published'}>
          {view === 'published' && <>
            <section className="forecast-explainer" aria-labelledby="publication-guide-title">
              <h3 id="publication-guide-title">Зачем нужен журнал публикаций</h3>
              <p>Журнал хранит прогнозы, которые сервис выдал в работе. Здесь можно проверить, какую оценку он сохранил, когда это произошло и что показали торги позже. Для проверки модели на исторических датах есть вкладка «Тест модели».</p>
              <dl>
                <dt>Дата прогноза</dt><dd>Дата закрытия IMOEX, от которого отсчитываются следующие пять сессий. Время под графиком показывает, когда сервис сохранил прогноз.</dd>
                <dt>Версия модели</dt><dd>Если в журнале есть несколько версий, можно выбрать прогнозы одной из них. При одной записи за выбранную версию на графике видны отдельные точки.</dd>
                <dt>Факт</dt><dd>Измеренная волатильность за пять сессий после даты прогноза. Она появится после пятого закрытия.</dd>
              </dl>
            </section>
            <ReportDates rows={published} selection={publishedDate} setSelection={setPublishedDate}
              version={version} versions={versions} setVersion={setVersion} />
            <p className="journal-summary">
              {timely.length ? <>Своевременных прогнозов с фактом {timely.length} · MAE модели {mae('prediction_pct')} п. п. · MAE ориентира {mae('baseline_pct')} п. п.</>
                : 'Нет завершённых своевременных прогнозов для оценки ошибки.'}
            </p>
            <p className="history-description journal-note">MAE — средняя абсолютная ошибка. Модель сравнивается с ориентиром за пять предыдущих сессий на одних и тех же записях. В сводку входят прогнозы с известным фактом, сохранённые до даты первой из пяти сессий. При одной такой записи MAE отражает ошибку только этого прогноза.</p>
          </>}
        </section>
        <section className="history-content" id="test-panel" role="tabpanel" aria-label="Тест модели" hidden={view !== 'test'}>
          {view === 'test' && <>
            <section className="forecast-explainer" aria-labelledby="chart-guide-title">
              <h3 id="chart-guide-title">Как читать график</h3>
              <p>График помогает увидеть, когда модель точно оценила колебания и когда промахнулась. По горизонтали — дата прогноза, по вертикали — волатильность в процентах за сессию. Эти даты отложили для проверки. Для каждого прогноза модель использовала только данные, доступные к выбранной дате.</p>
              <dl>
                <dt>Прогноз</dt><dd>Зелёный пунктир. Оценка на следующие пять торговых сессий.</dd>
                <dt>Факт</dt><dd>Сплошная тёмная линия. Измеренная волатильность за те же пять сессий. Линия выше прогноза, когда движения оказались сильнее ожиданий.</dd>
                <dt>Ориентир</dt><dd>Точечная линия. Волатильность за пять уже завершившихся сессий. Нажмите «Ориентир» в легенде, чтобы сравнить с ним модель.</dd>
              </dl>
              <p>Выберите дату в списке или нажмите на точку графика. Под графиком появится абсолютная ошибка — разница между прогнозом и фактом в процентных пунктах. «Пятое закрытие» обозначает конец периода, за который рассчитан факт.</p>
            </section>
            <ReportDates rows={payload.history} selection={testDate} setSelection={setTestDate} />
            <TestMetrics payload={payload} />
          </>}
        </section>
      </article>
    </section>
  );
}

async function requestDashboard(refresh: boolean, signal?: AbortSignal): Promise<DashboardData> {
  const response = await fetch(refresh ? '/api/refresh' : '/api/dashboard', {
    method: refresh ? 'POST' : 'GET', signal,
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
    <Layout height="auto" content={
      <LayoutContent padding={0} isScrollable={false}>
        <section className="dashboard-shell" aria-labelledby="dashboard-title">
          <header className="dashboard-masthead">
            <section className="report-content">
              <section className="dashboard-header" aria-label="Индекс и обновление данных">
                <p className="market-name"><strong>IMOEX</strong><small>Индекс МосБиржи</small></p>
                <Button label={error && !payload ? 'Повторить загрузку' : 'Обновить данные'}
                  variant="ghost" size="lg" isLoading={loading} isDisabled={payload?.offline || waiting}
                  onClick={() => void load(Boolean(payload))} />
              </section>
              <hgroup className="dashboard-title">
                <h1 id="dashboard-title">Прогноз волатильности</h1>
                <p>Оценка дневных колебаний на ближайшие пять торговых сессий</p>
              </hgroup>
            </section>
          </header>
          <section className="report-content report-workspace">
            {error && <p className="state-message" role="alert">Не удалось получить данные. Попробуйте повторить запрос.</p>}
            {payload ? <>
              <section className="report-grid" aria-label="Прогноз и его история">
                <Overview payload={payload} waiting={waiting} />
                <Report payload={payload} />
              </section>
              <footer className="dashboard-footer">
                <a href="https://www.moex.com/ru/indices">Данные Московской биржи</a>
                <p>{methods[payload.method] ?? payload.method} · Версия {payload.model_version}</p>
              </footer>
            </> : loading && <p className="state-message" role="status">Загружаем прогноз и историю…</p>}
          </section>
        </section>
      </LayoutContent>
    } />
  );
}
