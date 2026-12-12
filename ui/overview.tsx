import {useEffect, useMemo, useRef, useState, type ReactNode} from 'react';
import {Button} from '@astryxdesign/core/Button';
import type {DashboardData} from './dashboard';
import {timestamp} from './format';
import {
  CalendarDays,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  Info,
  X,
  RefreshCw,
  Clock3,
  AlertCircle,
} from 'lucide-react';
import {
  type View,
  type Session,
  type Measure,
  marketData,
  MarketContext,
  useMarket,
  views,
  day,
  names,
  windowOf,
  num,
  delta,
  signed,
  pct,
} from './market';
import {Forecasts, History, ModelReview, Quote} from './insights';
import {MarketChart} from './market-chart';

const query = new URLSearchParams(location.search);
const screens = Object.keys(views) as View[];
function Logo() {
  return (
    <svg
      className="brand-icon"
      width="36"
      height="32"
      viewBox="0 0 36 32"
      fill="currentColor"
      aria-hidden="true"
    >
      <path d="M1 27 9 14H16L8 27Z M11 27 23 7H30L18 27Z M21 27 29 14H36L28 27Z" />
    </svg>
  );
}

function Calendar({value, choose, close}: {value: Session; choose: (r: Session) => void; close: () => void}) {
  const {rows, last, lookup} = useMarket();
  const [month, go] = useState(value.date.slice(0, 7));
  const [y, m] = month.split('-').map(Number);
  const a = rows[0].date.slice(0, 7),
    b = last.date.slice(0, 7);
  const offset = (new Date(month + '-01').getUTCDay() + 6) % 7;
  const length = new Date(Date.UTC(y, m, 0)).getUTCDate();
  const move = (n: number) => go(new Date(Date.UTC(y, m - 1 + n, 1)).toISOString().slice(0, 7));
  const pick = (r: Session) => {
    choose(r);
    close();
  };
  return (
    <>
      <header className="calendar-title">
        <button className="square" title="Предыдущий месяц" disabled={month <= a} onClick={() => move(-1)}>
          <ChevronLeft />
        </button>
        <select
          className="calendar-month"
          aria-label="Месяц и год"
          value={month}
          onChange={(event) => go(event.target.value)}
        >
          {[...new Set(rows.map((r) => r.date.slice(0, 7)))].map((key) => (
            <option key={key} value={key}>
              {names[Number(key.slice(5)) - 1]} {key.slice(0, 4)}
            </option>
          ))}
        </select>
        <button className="square" title="Следующий месяц" disabled={month >= b} onClick={() => move(1)}>
          <ChevronRight />
        </button>
      </header>
      <section className="month-grid">
        {['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс'].map((d) => (
          <small key={d}>{d}</small>
        ))}
        {Array.from({length}, (_, i) => {
          const date = month + '-' + String(i + 1).padStart(2, '0');
          return (
            <button
              key={date}
              style={i === 0 ? {gridColumn: offset + 1} : undefined}
              disabled={!lookup.has(date)}
              aria-label={day(date, true)}
              aria-pressed={date === value.date}
              onClick={() => pick(rows[lookup.get(date)!])}
            >
              {i + 1}
            </button>
          );
        })}
      </section>
      <Button label={'К последней сессии · ' + day(last.date)} onClick={() => pick(last)} />
    </>
  );
}

function Help() {
  const {last, data} = useMarket();
  return (
    <article className="explanation">
      <h3>Индекс и закрытие</h3>
      <p>
        Показаны данные основной сессии IMOEX из MOEX ISS. Изменение за день считается от предыдущего
        закрытия. Последняя доступная дата — {day(last.date, true)}.
      </p>
      <h3>Волатильность</h3>
      <p>
        Ridge оценивает масштаб дневных изменений на пяти следующих сессиях. Факт — корень из среднего
        квадрата пяти дневных доходностей. Рост и снижение одинаковой величины вносят равный вклад.
      </p>
      <p>
        Зелёные столбцы на мини-графике показывают, где текущая оценка находится среди прошлых завершённых
        окон.
      </p>
      <h3>Направление к пятому закрытию</h3>
      <p>
        Модель оценивает вероятность роста, снижения и равенства цен. Доли округлены. Кратковременные движения
        внутри окна итог не определяют.
      </p>
      {data.direction_experimental && (
        <p>
          Прогноз направления помечен как экспериментальный. Он не включается в журнал официальных публикаций.
        </p>
      )}
      <h3>Проверка прогноза</h3>
      <p>
        В ретроспективе {data.history.length} завершённых окон. Они пересекаются, поэтому размер выборки не
        равен числу независимых наблюдений. Log Loss сильнее штрафует уверенные ошибки. Brier измеряет средний
        квадрат ошибки вероятности. MAE и RMSE измеряют ошибку волатильности.
      </p>
      <p>
        Прогноз пересчитывается после поступления нового основного закрытия. Если биржа недоступна,
        сохраняются дата и горизонт предыдущей оценки.
      </p>
    </article>
  );
}

type Modal = 'date' | 'help' | null;
type ViewProps = {
  selected: Session;
  goTo: (r: Session) => void;
  explain: () => void;
  plot: React.ComponentProps<typeof MarketChart>;
};

export function Daily({selected, goTo, explain, plot}: ViewProps) {
  return (
    <section className="daily frame">
      <Forecasts selected={selected} explain={explain} />
      <MarketChart {...plot} />
      <History selected={selected} select={goTo} />
    </section>
  );
}
export function Terminal({selected, goTo, explain, plot}: ViewProps) {
  const {rows, lookup, last} = useMarket();
  const r = selected;
  const movement = delta(r);
  const i = lookup.get(r.date)!;
  return (
    <section className="terminal frame">
      <header className="terminal-quote">
        <h1>IMOEX</h1>
        <strong>{num(r.close)}</strong>
        {movement != null && <b className={movement >= 0 ? 'positive' : 'negative'}>{signed(movement)}%</b>}
        <p>Смена сессии</p>
        <button
          className="square"
          title="Предыдущая сессия"
          disabled={i === 0}
          onClick={() => goTo(rows[i - 1])}
        >
          <ChevronLeft />
        </button>
        <time>{day(r.date, true)}</time>
        <button
          className="square"
          title="Следующая сессия"
          disabled={r === last}
          onClick={() => goTo(rows[i + 1])}
        >
          <ChevronRight />
        </button>
      </header>
      <section className="terminal-grid">
        <section className="series">
          <MarketChart {...plot} terminal />
          <History selected={r} select={goTo} terminal />
        </section>
        <aside className="rail">
          <Forecasts selected={selected} explain={explain} />
          <article className="sheet outcome">
            <h2>Итог окна</h2>
            {r.change === null ? (
              <p className="hint">
                {r.sessions.length === 5
                  ? 'Факт появится после подтверждения закрытия ' + day(r.sessions[4], true) + '.'
                  : 'Недостаточно данных для определения даты пятого закрытия.'}
              </p>
            ) : (
              <>
                <p>
                  Изменение <b className={r.change >= 0 ? 'positive' : 'negative'}>{signed(r.change)}%</b>
                </p>
                <p>
                  Волатильность <b>{pct(r.actual)}</b>
                </p>
                <p>
                  Ошибка прогноза{' '}
                  <b>
                    {r.volatility != null && r.actual != null
                      ? num(Math.abs(r.volatility - r.actual)) + ' п. п.'
                      : '—'}
                  </b>
                </p>
              </>
            )}
          </article>
        </aside>
      </section>
    </section>
  );
}

type OverviewProps = {
  payload: DashboardData;
  loading: boolean;
  waiting: boolean;
  refresh: () => void;
  children: ReactNode;
  error: boolean;
};

export function Overview(props: OverviewProps) {
  const market = useMemo(() => marketData(props.payload), [props.payload]);
  return (
    <MarketContext.Provider value={market}>
      <Workspace {...props} />
    </MarketContext.Provider>
  );
}

function Workspace({payload, loading, waiting, refresh, children, error}: OverviewProps) {
  const {rows, last, lookup, hasDirection} = useMarket();
  const [screen, setScreen] = useState<View>(
    () => screens.find((v) => v === query.get('view')) ?? 'overview',
  );
  const [date, setDate] = useState<string | null>(() => {
    // The old standalone prototype pinned its snapshot date even without a user selection.
    const d = query.has('variant') ? null : query.get('date');
    return d && lookup.has(d) ? d : null;
  });
  const [end, setEnd] = useState<string | null>(date);
  const selected = date && lookup.has(date) ? rows[lookup.get(date)!] : last;
  const anchor = end && lookup.has(end) ? rows[lookup.get(end)!] : last;
  const [metric, setMeasure] = useState<Measure>('close');
  const measure = metric === 'up' && !hasDirection ? 'close' : metric;
  const [period, choosePeriod] = useState('3М');
  const [modes, chooseMode] = useState({overview: false, terminal: true, quality: false});
  const [modal, open] = useState<Modal>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const range = windowOf(rows, period, anchor);
  const points = range.includes(selected) ? range : windowOf(rows, period, selected);
  const select = (r: Session) => setDate(r === last ? null : r.date);
  const goTo = (r: Session) => {
    if (!points.includes(r) || r === last) setEnd(r === last ? null : r.date);
    select(r);
    window.scrollTo?.({top: 0});
  };
  const show = (v: View) => {
    setScreen(v);
    window.scrollTo?.({top: 0});
  };
  const explain = () => open('help');
  const choose = (r: Session) => {
    select(r);
    setEnd(r === last ? null : r.date);
    window.scrollTo?.({top: 0});
  };
  const plot = {
    points,
    selected,
    select,
    measure,
    setMeasure,
    period,
    setPeriod: (p: string) => {
      choosePeriod(p);
      if (!windowOf(rows, p, anchor).includes(selected)) setEnd(selected === last ? null : selected.date);
    },
    candles: modes[screen],
    setCandles: (on: boolean) => chooseMode({...modes, [screen]: on}),
  };
  useEffect(() => {
    document.title = views[screen] + ' · IMOEX';
    const url = new URL(location.href);
    url.searchParams.delete('variant');
    url.searchParams.set('view', screen);
    if (date) url.searchParams.set('date', date);
    else url.searchParams.delete('date');
    try {
      window.history.replaceState(null, '', url.href);
    } catch {
      /* Local file URLs can restrict history updates. */
    }
  }, [date, screen]);
  useEffect(() => {
    if (modal && !dialog.current?.open) dialog.current?.showModal();
    if (!modal && dialog.current?.open) dialog.current.close();
  }, [modal]);
  const {market, data, offline, problem, refresh_in_progress: busy} = payload;
  const age = market.freshness;
  const delayed = age === 'stale';
  const source = offline
    ? 'Автономный режим'
    : data.status === 'cache'
      ? 'Сохранённые данные'
      : data.status === 'snapshot'
        ? 'Снимок MOEX ISS'
        : delayed
          ? 'Архив MOEX ISS'
          : 'MOEX ISS';
  const checked = data.updated_at ? 'Проверка ' + timestamp(data.updated_at) + ' МСК' : null;
  const common = {selected, goTo, plot, explain};
  return (
    <section className={'report view-' + screen}>
      <header className="mast">
        <section className="frame nav-shell">
          <button
            className="brand"
            aria-label="IMOEX · к обзору"
            onClick={() => {
              choose(last);
              show('overview');
            }}
          >
            <Logo />
            IMOEX
          </button>
          <nav className="main-nav" aria-label="Разделы">
            {screens.map((k) => (
              <button key={k} aria-current={k === screen ? 'page' : undefined} onClick={() => show(k)}>
                {views[k]}
              </button>
            ))}
          </nav>
          <aside className="mast-tools">
            <button
              type="button"
              className="help refresh"
              title={
                offline
                  ? 'Автономный режим'
                  : waiting
                    ? 'Повторная проверка скоро будет доступна'
                    : 'Проверить данные MOEX ISS'
              }
              aria-label="Обновить данные"
              aria-busy={loading || busy}
              disabled={loading || waiting || offline || busy}
              onClick={refresh}
            >
              <RefreshCw />
            </button>
            {screen !== 'quality' && (
              <button className="date-choice" onClick={() => open('date')} aria-haspopup="dialog">
                <CalendarDays />
                {day(selected.date, true)}
                <ChevronDown />
              </button>
            )}
            <button
              className="help"
              title="О расчётах"
              aria-label="О расчётах"
              aria-haspopup="dialog"
              onClick={explain}
            >
              <CircleHelp />
            </button>
          </aside>
        </section>
        {screen === 'overview' && (
          <section className="frame mast-body">
            <Quote selected={selected} />
            <aside className="asof">
              <p>
                <Clock3 />
                Сегодня, {day(market.today, true)} · МСК
              </p>
            </aside>
          </section>
        )}
        <section className="frame live-status source-note" role="status">
          <p className="today-mobile">Сегодня, {day(market.today, true)} · МСК</p>
          <p className="source-state">
            {source} · Последнее закрытие {day(last.date, true)}
            {checked && ' · ' + checked}
          </p>
          {loading || busy ? <p>Проверяем новые закрытия…</p> : null}
          {delayed && (
            <p className="freshness">
              <AlertCircle /> Данные устарели. По календарю ожидается закрытие за{' '}
              {day(market.expected_date!, true)}. Окно рассчитано от сохранённой даты.
            </p>
          )}
          {age === 'awaiting_close' && (
            <p className="freshness">Ждём основного закрытия за {day(market.today, true)}.</p>
          )}
          {age === 'unknown' && <p className="freshness">Актуальность нельзя подтвердить по календарю.</p>}
          {selected !== last && (
            <button className="return-latest" onClick={() => choose(last)}>
              К последнему закрытию · {day(last.date)}
            </button>
          )}
          {problem && <p>{problem}</p>}
          {error && (
            <p role="alert">
              Не удалось обновить данные. Показан прежний отчёт{checked ? ' · ' + checked : ''}.
            </p>
          )}
          {payload.direction_status === 'unavailable' && <p>Прогноз направления пока недоступен.</p>}
          {payload.direction_status === 'insufficient_history' && (
            <p>Для направления не хватает непрерывной истории.</p>
          )}
        </section>
      </header>
      {screen === 'overview' ? (
        <Daily {...common} />
      ) : screen === 'terminal' ? (
        <Terminal {...common} />
      ) : (
        <ModelReview
          explain={explain}
          select={(r) => {
            choose(r);
            show('terminal');
          }}
        />
      )}
      <section className="frame archive">{children}</section>
      <footer className="frame foot">
        <p>
          <a href="https://www.moex.com/ru/indices">Московская биржа · IMOEX</a> · {payload.method}{' '}
          {payload.model_version}
        </p>
        <p>
          По закрытию {day(last.date, true)}{' '}
          <button onClick={explain}>
            О расчётах <Info />
          </button>
        </p>
      </footer>
      <dialog
        className={'pop ' + (modal === 'date' ? 'calendar' : '')}
        ref={dialog}
        onClose={() => open(null)}
        aria-labelledby="modal-heading"
        onClick={(e) => {
          if (e.target === e.currentTarget) dialog.current?.close();
        }}
      >
        <section>
          <header>
            <h2 id="modal-heading">{modal === 'date' ? 'Выберите сессию' : 'Как читать прогноз'}</h2>
            <button
              className="square"
              title="Закрыть"
              aria-label="Закрыть"
              onClick={() => dialog.current?.close()}
            >
              <X />
            </button>
          </header>
          {modal === 'date' ? (
            <Calendar value={selected} choose={choose} close={() => dialog.current?.close()} />
          ) : (
            <Help />
          )}
        </section>
      </dialog>
    </section>
  );
}
