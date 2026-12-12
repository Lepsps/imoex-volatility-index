import React from 'react';
import {day, number, percent} from './format';

export type Direction = {
  as_of_date: string;
  model_version: string;
  method?: string;
  reference_up?: number | null;
  reference_down?: number | null;
  p_up: number;
  p_down: number;
  p_flat: number;
  thresholds: {
    threshold_pct: number;
    p_up_at_least_threshold: number | null;
    p_down_at_least_threshold: number | null;
  }[];
};

export type Outcome = Direction & {
  target_end: string | null;
  actual_return_pct: number | null;
  completed?: number;
  published_at_utc?: string;
  evaluation_status?: 'on_time' | 'late' | 'unknown' | 'pending';
};

export function probability(value: number) {
  if (value > 0 && value < 0.001) return 'менее 0,1%';
  if (value < 1 && value > 0.999) return 'более 99,9%';
  return (value * 100).toLocaleString('ru-RU', {maximumFractionDigits: 1}) + '%';
}

export function oddsLabels(point: Direction) {
  const values = [point.p_up, point.p_down, point.p_flat];
  const tenths = values.map((v) => Math.floor(1000 * v));
  const order = values.map((p, i) => ({i, rest: 1000 * p - tenths[i]})).sort((a, b) => b.rest - a.rest);
  for (const item of order.slice(0, 1000 - tenths.reduce((a, b) => a + b, 0))) tenths[item.i]++;
  return values.map((value, i) =>
    (value > 0 && value < 0.001) || (value < 1 && value > 0.999)
      ? probability(value)
      : probability(tenths[i] / 1000),
  );
}

export function Thresholds({point}: {point: Direction}) {
  return (
    <>
      {point.thresholds.map((t) => (
        <React.Fragment key={t.threshold_pct}>
          {t.p_up_at_least_threshold != null && (
            <p className="threshold">
              Рост не менее чем на {percent(t.threshold_pct)}
              <strong>{probability(t.p_up_at_least_threshold)}</strong>
            </p>
          )}
          {t.p_down_at_least_threshold != null && (
            <p className="threshold">
              Снижение не менее чем на {percent(t.threshold_pct)}
              <strong>{probability(t.p_down_at_least_threshold)}</strong>
            </p>
          )}
        </React.Fragment>
      ))}
    </>
  );
}

export function DirectionPanel({point, experimental}: {point: Direction; experimental: boolean}) {
  const labels = oddsLabels(point);
  return (
    <section className="direction-panel" aria-labelledby="direction-title">
      <h2 id="direction-title">Направление к пятому закрытию</h2>
      {experimental && <p className="experiment">Экспериментальный прогноз</p>}
      <dl className="odds">
        <dt>Вероятность роста</dt>
        <dd>{labels[0]}</dd>
        <dt>Снижения</dt>
        <dd>{labels[1]}</dd>
      </dl>
      <section className="probability-track" aria-hidden="true">
        <i style={{flex: point.p_up}} />
        <i style={{flex: point.p_flat}} />
        <i style={{flex: point.p_down}} />
      </section>
      <p className="muted">Равное закрытие · {labels[2]}</p>
      <Thresholds point={point} />
      <p>
        Сравниваем индекс на пятом закрытии с уровнем {day(point.as_of_date)}. Касание порога раньше этой даты
        не учитывается.
      </p>
      <p className="muted">
        Равенство оценивается по доле совпадений в прошлых окнах со сглаживанием. Для редких исходов мало
        наблюдений.
      </p>
      <p className="muted">Версия {point.model_version}</p>
    </section>
  );
}

export function ProbabilityMetrics({rows, event}: {rows: Outcome[]; event: 'p_up' | 'p_down'}) {
  const valid = rows.filter(
    (r) => r.actual_return_pct != null && (!r.published_at_utc || r.evaluation_status === 'on_time'),
  );
  if (!valid.length) return <p className="muted">Для оценки пока нет завершённых своевременных прогнозов.</p>;
  const growth = event === 'p_up';
  const ref = growth ? 'reference_up' : 'reference_down';
  const actual = (r: Outcome) => Number(growth ? r.actual_return_pct! > 0 : r.actual_return_pct! < 0);
  const mean = (fn: (r: Outcome) => number) => valid.reduce((s, r) => s + fn(r), 0) / valid.length;
  const edges = [0, 0.3, 0.4, 0.45, 0.55, 0.6, 0.7, 1];
  function metrics(field: typeof event | typeof ref) {
    const loss = mean(
      (r) => -Math.log(Math.max(1e-15, Math.min(1 - 1e-15, actual(r) ? r[field]! : 1 - r[field]!))),
    );
    return (
      <>
        Log Loss {number(loss, 4)} · Brier Score{' '}
        {number(
          mean((r) => (r[field]! - actual(r)) ** 2),
          4,
        )}
      </>
    );
  }
  return (
    <details className="test-metrics">
      <summary>
        Проверка вероятности {growth ? 'роста' : 'снижения'} · {valid.length} дат
      </summary>
      <p>Модель · {metrics(event)}</p>
      {valid.every((r) => r[ref] != null) && <p>Историческая частота · {metrics(ref)}</p>}
      <p className="muted">
        Log Loss сильнее штрафует уверенные ошибки. Brier Score измеряет средний квадрат разницы между
        вероятностью и исходом. Для обеих метрик меньшее значение лучше.
      </p>
      <p>Калибровка показывает, совпадает ли частота события с обещанной вероятностью.</p>
      <section className="table-scroll" tabIndex={0} aria-label="Калибровка">
        <table>
          <thead>
            <tr>
              <th>Диапазон</th>
              <th>Дат</th>
              <th>Средний прогноз</th>
              <th>Частота по факту</th>
            </tr>
          </thead>
          <tbody>
            {edges.slice(1).map((max, i) => {
              const part = valid.filter((r) => r[event] >= edges[i] && (max === 1 || r[event] < max));
              return (
                <tr key={max}>
                  <th scope="row">
                    {number(edges[i] * 100, 0)}–{number(max * 100, 0)}%
                  </th>
                  <td>
                    {part.length}
                    {part.length > 0 && part.length < 20 && ' · мало наблюдений'}
                  </td>
                  <td>
                    {part.length ? probability(part.reduce((s, r) => s + r[event], 0) / part.length) : '—'}
                  </td>
                  <td>{part.length ? probability(part.filter(actual).length / part.length) : '—'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>
    </details>
  );
}
