import {useState} from 'react';
import {Thresholds} from './direction';
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  CalendarRange,
  ChartNoAxesCombined,
  ChevronRight,
  FlaskConical,
  Info,
  ArrowRight,
} from 'lucide-react';
import {Button} from '@astryxdesign/core/Button';
import {
  type Session,
  day,
  num,
  pct,
  chance,
  odds,
  signed,
  delta,
  duration,
  useMarket,
  weekdays,
} from './market';

type InfoProps = {selected: Session; explain: () => void};
export function Quote({selected: r}: {selected: Session}) {
  const change = delta(r);
  return (
    <section className="quote" aria-live="polite">
      <h1>Индекс МосБиржи</h1>
      <section className="quote-value">
        <strong>{num(r.close)}</strong>
        {change !== null && r.previous !== null && (
          <>
            <p className={change >= 0 ? 'gain' : 'loss'}>
              {change >= 0 ? <ArrowUpRight /> : <ArrowDownRight />}
              {signed(change)}%
            </p>
            <small>{signed(r.close - r.previous)} п. за день</small>
          </>
        )}
      </section>
    </section>
  );
}

export function Forecasts({selected: r, explain}: InfoProps) {
  const finish = r.sessions.at(-1);
  const {last, data} = useMarket();
  const archive = r !== last || data.market.freshness === 'stale' || data.offline;
  const [up, down, flat] = odds(r);
  const max = Math.max(1, ...r.density);
  const mark = Math.min(35, Math.floor((r.volatility ?? 0) * 12));
  return (
    <section
      className={'forecast-block sheet' + (!r.odds ? ' single-forecast' : '')}
      aria-label="Прогноз на пять сессий"
    >
      <article className="horizon">
        <h2>
          <CalendarRange />
          {archive ? 'Архив · 5 сессий' : 'Прогноз на 5 сессий'}
        </h2>
        <strong>{duration(r)}</strong>
        <ol aria-label="Основные торговые сессии">
          {r.sessions.map((d) => (
            <li key={d} title={day(d, true)}>
              <small>{weekdays[new Date(d).getUTCDay()]}</small>
              <time dateTime={d}>{Number(d.slice(8))}</time>
            </li>
          ))}
        </ol>
      </article>
      <article className="vol">
        <h2>
          <Activity />
          Волатильность
          <button className="inline-help" onClick={explain} aria-label="Как рассчитывается волатильность">
            <Info />
          </button>
        </h2>
        {r.volatility === null ? (
          <p className="hint">
            {r === last ? 'Недостаточно данных для оценки' : 'На эту дату нет сохранённого прогноза'}
          </p>
        ) : (
          <>
            <section className="vol-middle">
              <p>
                <strong className="forecast-number">
                  {num(r.volatility)}
                  <small>%</small>
                </strong>
                <small>за сессию</small>
              </p>
              {r.percentile !== null && (
                <svg
                  className="hist"
                  viewBox="0 0 180 65"
                  role="img"
                  aria-label={
                    'Распределение прошлой волатильности. Ниже прогноза ' + r.percentile + ' процентов окон'
                  }
                >
                  <title>
                    Распределение завершённых окон по волатильности за сессию. Справа собраны значения от 3%.
                  </title>
                  {r.density.map((v, i) => {
                    const height = 2 + (v / max) * 50;
                    return (
                      <rect
                        key={i}
                        x={i * 5}
                        y={60 - height}
                        height={height}
                        width={3.5}
                        rx={1.4}
                        fill={i < mark ? 'var(--bar-active)' : 'var(--bar)'}
                      />
                    );
                  })}
                  <path d={'M' + (mark * 5 + 2) + ' 5v57'} stroke="var(--strong)" strokeWidth="2" />
                  <circle cx={mark * 5 + 2} cy="5" r="3.5" fill="var(--strong)" />
                </svg>
              )}
            </section>
            <p className="hint">
              {r.percentile !== null && (
                <>
                  Выше <b>{r.percentile}%</b> прошлых значений
                </>
              )}
              {r.baseline !== null && (
                <small>
                  {r.percentile != null ? ' · ' : ''}За прошлые 5 сессий {pct(r.baseline)}
                </small>
              )}
            </p>
          </>
        )}
      </article>
      {r.odds && (
        <article className="odds direction-panel">
          <h2>
            <ChartNoAxesCombined />
            Направление{' '}
            {r.experimental && (
              <em className="experiment">
                <FlaskConical />
                Эксперимент
              </em>
            )}
          </h2>
          <section className="split-prob">
            <p>
              <ArrowUpRight />
              Рост <strong>{up}</strong>
            </p>
            <p>
              <ArrowDownRight />
              Снижение <strong>{down}</strong>
            </p>
          </section>
          <section className="prob-band" aria-hidden="true">
            <i style={{flex: r.odds.p_up}} />
            <i style={{flex: r.odds.p_down}} />
          </section>
          <p className="hint">
            Без изменения · {flat}
            {finish && <small>К {day(finish)}</small>}
          </p>
          <Thresholds point={r.odds} />
        </article>
      )}
    </section>
  );
}

export function History({
  select,
  selected,
  terminal = false,
}: {
  select: (r: Session) => void;
  selected: Session;
  terminal?: boolean;
}) {
  const {rows, hasDirection} = useMarket();
  const [limit, more] = useState(5);
  const [filter, set] = useState('Все');
  const list = rows
    .filter((r) => filter === 'Все' || (filter === 'Есть факт' ? r.change !== null : r.change === null))
    .reverse();
  return (
    <section className="sheet history-table">
      <header>
        <h2>{terminal ? 'Сессии' : 'История прогнозов'}</h2>
        <nav className="seg" aria-label="Статус окна">
          {['Все', 'Есть факт', 'Ожидают'].map((k) => (
            <button
              key={k}
              aria-pressed={filter === k}
              onClick={() => {
                set(k);
                more(5);
              }}
            >
              {k}
            </button>
          ))}
        </nav>
      </header>
      <section className="scroll">
        <table>
          <thead>
            <tr>
              <th>Дата</th>
              <th>Индекс</th>
              <th>За день</th>
              <th>Волатильность</th>
              {hasDirection && <th>Шанс роста</th>}
              <th>За 5 сессий</th>
              <th aria-label="Открыть" />
            </tr>
          </thead>
          <tbody>
            {list.slice(0, limit).map((r) => (
              <tr key={r.date} aria-current={r === selected ? 'date' : undefined} onClick={() => select(r)}>
                <td>
                  <button>{day(r.date, true)}</button>
                </td>
                <td>{num(r.close)}</td>
                <td
                  className={r.previous === null ? 'quiet' : r.close >= r.previous ? 'positive' : 'negative'}
                >
                  {r.previous === null ? '—' : signed(delta(r)!) + '%'}
                </td>
                <td>{pct(r.volatility)}</td>
                {hasDirection && (
                  <td>
                    {odds(r)[0]}
                    {r.experimental && <small>Эксперимент</small>}
                  </td>
                )}
                <td className={r.change === null ? 'quiet' : r.change >= 0 ? 'positive' : 'negative'}>
                  {r.change === null
                    ? r.sessions.length === 5
                      ? 'До ' + day(r.sessions[4])
                      : '—'
                    : signed(r.change) + '%'}
                </td>
                <td>
                  <ChevronRight size={16} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      {limit < list.length && (
        <footer>
          <Button label="Показать ещё 10" variant="ghost" onClick={() => more(limit + 10)} />
        </footer>
      )}
    </section>
  );
}

type Example = {date: string; value: number; actual: number; reference: number};
const average = (data: Example[], fn: (r: Example) => number) =>
  data.reduce((sum, r) => sum + fn(r), 0) / data.length;
export function ModelReview({select, explain}: {select: (r: Session) => void; explain: () => void}) {
  const {data, version, lookup, rows} = useMarket();
  const directions: Example[] = (data.direction_history ?? []).flatMap((r) =>
    r.actual_return_pct != null && r.reference_up != null
      ? [{date: r.as_of_date, value: r.p_up, actual: r.actual_return_pct, reference: r.reference_up}]
      : [],
  );
  const vols: Example[] = data.history.flatMap((r) =>
    r.target_pct != null
      ? [{date: r.as_of_date, value: r.prediction_pct, actual: r.target_pct, reference: r.baseline_pct}]
      : [],
  );
  const [showOdds, change] = useState(true);
  const odds = showOdds && directions.length > 0;
  const tested = odds ? directions : vols;
  const [year, setYear] = useState('Все годы');
  const years = ['Все годы', ...new Set(tested.map((r) => r.date.slice(0, 4)))];
  const currentYear = years.includes(year) ? year : years[0];
  const sample = tested.filter((r) => currentYear === years[0] || r.date.startsWith(currentYear));
  if (!sample.length) return <section className="model-page">Нет завершённых окон для проверки.</section>;
  const truth = (r: Example) => Number(r.actual > 0);
  const log = (fn: (r: Example) => number) =>
    average(sample, (r) => -Math.log(Math.max(1e-15, Math.min(1 - 1e-15, truth(r) ? fn(r) : 1 - fn(r)))));
  const brier = (fn: (r: Example) => number) => average(sample, (r) => (truth(r) - fn(r)) ** 2);
  const mae = (fn: (r: Example) => number) => average(sample, (r) => Math.abs(r.actual - fn(r)));
  const rmse = (fn: (r: Example) => number) => Math.sqrt(average(sample, (r) => (r.actual - fn(r)) ** 2));
  const model = (r: Example) => r.value;
  const ref = (r: Example) => r.reference;
  const loss = odds ? log : mae;
  const secondary = odds ? brier : rmse;
  const bins = odds ? [0, 0.3, 0.4, 0.45, 0.55, 0.6, 0.7, 1.01] : [0, 0.5, 1, 1.5, 2, 2.5, Infinity];
  const groups = bins.slice(1).map((max, i) => {
    const part = sample.filter((r) => model(r) >= bins[i] && model(r) < max);
    const label = odds
      ? num(bins[i] * 100, 0) + '–' + num(Math.min(max, 1) * 100, 0) + '%'
      : (max === Infinity ? 'от ' + num(bins[i], 1) : num(bins[i], 1) + '–' + num(max, 1)) + '%';
    return {
      label,
      count: part.length,
      prediction: part.length ? average(part, model) : 0,
      fact: part.length ? average(part, (r) => (odds ? truth(r) : r.actual!)) : 0,
    };
  });
  const scale = odds ? 1 : Math.max(...groups.flatMap((g) => [g.fact, g.prediction]), 1);
  const format = (value: number) => (odds ? chance(value) : pct(value));
  const eligible = sample.filter((r) => lookup.has(r.date));
  const cases = [...eligible].sort(
    (a, b) =>
      Math.abs(model(b) - (odds ? truth(b) : b.actual)) - Math.abs(model(a) - (odds ? truth(a) : a.actual)),
  );
  const dateCases = [...new Set([cases[0], cases.at(-1), eligible.at(-1)])].filter((r): r is Example => !!r);
  return (
    <section className="model-page">
      <header className="review-top">
        <section>
          <h1>Качество модели</h1>
          <p>
            {day(sample[0].date, true)} — {day(sample.at(-1)!.date, true)} · {sample.length} дат прогноза
          </p>
        </section>
        <nav className="seg" aria-label="Год">
          {years.map((y) => (
            <button key={y} aria-pressed={currentYear === y} onClick={() => setYear(y)}>
              {y}
            </button>
          ))}
        </nav>
      </header>
      <nav className="indicators" aria-label="Выбор модели">
        {directions.length > 0 && (
          <button aria-pressed={odds} onClick={() => change(true)}>
            Направление{data.direction_experimental ? ' · Эксперимент' : ''}
          </button>
        )}
        <button aria-pressed={!odds} onClick={() => change(false)}>
          Волатильность
        </button>
      </nav>
      <section className="review-grid">
        <article className="sheet calibration">
          <h2>{odds ? 'Как часто индекс действительно рос' : 'Оценка и фактическая волатильность'}</h2>
          <section className="keys">
            <strong className="pred-key">Прогноз</strong>
            <strong className="fact-key">Факт</strong>
          </section>
          {groups.map((g) => (
            <section className="bin" key={g.label}>
              <p>
                {g.label}
                <small>{g.count} дат</small>
              </p>
              {g.count > 0 ? (
                <section className="comparison">
                  {[g.prediction, g.fact].map((v, i) => (
                    <p key={i}>
                      <i style={{width: (100 * v) / scale + '%'}} />
                      <b>{format(v)}</b>
                    </p>
                  ))}
                </section>
              ) : (
                <p className="quiet">Нет наблюдений</p>
              )}
            </section>
          ))}
          <p className="hint">В группах с числом дат меньше 20 оценка неустойчива.</p>
        </article>
        <aside className="review-aside">
          <article className="sheet">
            <h2>Сравнение с ориентиром</h2>
            <table>
              <thead>
                <tr>
                  <th>Ошибка</th>
                  <th>{odds ? 'Бустинг' : 'Ridge'}</th>
                  <th>Ориентир</th>
                </tr>
              </thead>
              <tbody>
                {[loss, secondary].map((fn, i) => (
                  <tr key={i}>
                    <td>{(odds ? ['Log Loss', 'Brier'] : ['MAE', 'RMSE'])[i]}</td>
                    <td>
                      <b>{num(fn(model), 4)}</b>
                    </td>
                    <td>{num(fn(ref), 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="hint">
              Чем меньше значение, тем лучше. Ориентир —{' '}
              {odds
                ? 'историческая частота роста на доступных к дате данных.'
                : 'волатильность за пять предыдущих сессий. Ошибки указаны в п. п.'}
            </p>
            {odds && data.direction_experimental && (
              <p className="note">
                Эксперимент. Для подтверждения нужны новые закрытия. Историческая точность не гарантирует
                результат прогноза.
              </p>
            )}
            <button className="text-link" onClick={explain}>
              Как устроена проверка <ArrowRight />
            </button>
          </article>
          <article className="sheet cases">
            <h2>Разобрать прогноз</h2>
            {dateCases.map((r) => (
              <button key={r.date} onClick={() => select(rows[lookup.get(r.date)!])}>
                <time>{day(r.date, true)}</time>
                <strong>{format(model(r))}</strong>
                <ArrowRight />
                <b className={!odds ? '' : r.actual > 0 ? 'positive' : 'negative'}>
                  {odds ? signed(r.actual) + '%' : pct(r.actual!)}
                </b>
                <ChevronRight />
              </button>
            ))}
            <small className="quiet">
              {odds ? 'Вероятность роста и итог за пять сессий' : 'Прогноз и факт за сессию'}
            </small>
          </article>
        </aside>
      </section>
      <footer className="quiet">Версия {odds ? version : data.model_version}</footer>
    </section>
  );
}
