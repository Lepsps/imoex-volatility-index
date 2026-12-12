import {useEffect, useRef, useState} from 'react';
import {ChartCandlestick, ChartLine, Download, Maximize2, Minimize2} from 'lucide-react';
import {
  type Session,
  type Measure,
  day,
  num,
  pct,
  odds,
  signed,
  tabs,
  periods,
  csv,
  months,
  delta,
  useMarket,
} from './market';

type PlotProps = {
  points: Session[];
  measure: Measure;
  candles: boolean;
  selected: Session;
  select: (s: Session) => void;
};
type ChartProps = PlotProps & {
  period: string;
  setPeriod: (p: string) => void;
  setMeasure: (m: Measure) => void;
  setCandles: (b: boolean) => void;
  terminal?: boolean;
};

const measureText = (r: Session, m: Measure) =>
  m === 'close' ? num(r.close) : m === 'up' ? odds(r)[0] : pct(r.volatility);
const labelDate = (text: string, span: number) => {
  if (span < 150) return day(text);
  const [y, m] = text.split('-');
  return months[+m - 1] + ' ' + y.slice(2);
};
const tickStep = (range: number) => {
  const raw = range / 4;
  const order = 10 ** Math.floor(Math.log10(raw || 1));
  return order * ([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((i) => order * i >= raw) ?? 10);
};

export function Plot({points, measure: m, candles, selected, select}: PlotProps) {
  const box = useRef<HTMLElement>(null);
  const [extent, setExtent] = useState({w: 1060, h: 296});
  const [over, setOver] = useState<number | null>(null);
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => {
      const w = Math.round(e.contentRect.width),
        h = Math.round(e.contentRect.height);
      if (w > 0 && h > 0) setExtent({w, h});
    });
    if (box.current) ro.observe(box.current);
    return () => ro.disconnect();
  }, []);
  useEffect(() => setOver(null), [points[0].date, points.at(-1)?.date, m, candles]);
  const {w, h} = extent,
    n = points.length;
  const line = m === 'close' && !candles;
  const sticks = m === 'close' && candles;
  const small = w < 560;
  const pad = small ? 6 : 10,
    top = 17,
    bottom = h - 31,
    end = w - (small ? 69 : 87);
  const index = Math.max(0, points.indexOf(selected));
  const pointer = over === null ? index : Math.min(over, n - 1);
  const focused = points[pointer];
  const chartWidth = end - pad;
  const dx = chartWidth / Math.max(1, n - 1);
  const x = (i: number) => (n === 1 ? pad + chartWidth / 2 : pad + i * dx);
  const val = (p: Session) => (m === 'up' ? (p.odds ? p.odds.p_up * 100 : null) : p[m]);
  const values = points
    .flatMap((r) =>
      sticks ? [r.high, r.low, r.close] : m === 'volatility' ? [r.volatility, r.actual] : [val(r)],
    )
    .filter((v): v is number => v !== null);
  const low = values.length ? Math.min(...values) : 0,
    high = values.length ? Math.max(...values) : 1;
  const span = Math.max(high - low, m === 'close' ? 20 : m === 'up' ? 5 : 0.2);
  const step = m === 'up' ? 25 : tickStep(span);
  const min = m === 'up' ? 0 : Math.max(0, low - span * 0.12);
  const max = m === 'up' ? 100 : high + span * 0.12;
  const y = (value: number) => bottom - ((value - min) / (max - min)) * (bottom - top);
  const ticks = Array.from(
    {length: Math.floor(max / step) - Math.ceil(min / step) + 1},
    (_, i) => (Math.ceil(min / step) + i) * step,
  );
  const dates = Math.max(2, Math.min(n, Math.floor(chartWidth / (small ? 78 : 124)) + 1));
  const series = (value: (row: Session) => number | null) => {
    let gap = true;
    return points
      .map((row, i) => {
        const v = value(row);
        if (v === null) {
          gap = true;
          return '';
        }
        const action = gap ? 'M' : 'L';
        gap = false;
        return action + x(i).toFixed(2) + ' ' + y(v).toFixed(2);
      })
      .join(' ');
  };
  const path = series(val);
  const focusValue = val(focused);
  const lineY = focusValue === null ? -100 : y(focusValue);
  const tagW = small ? 62 : 76;
  const candleW = Math.min(13, Math.max(1, dx * 0.63));
  const countY = small ? 11 : 12;
  const gx = x(pointer);
  const dateSlots =
    n === 1 ? [0] : Array.from({length: dates}, (_, i) => Math.round((i * (n - 1)) / (dates - 1)));
  function fromX(e: React.PointerEvent<SVGSVGElement> | React.MouseEvent<SVGSVGElement>) {
    const px =
      ((e.clientX - e.currentTarget.getBoundingClientRect().left) * w) /
      e.currentTarget.getBoundingClientRect().width;
    return Math.max(0, Math.min(n - 1, Math.round((px - pad) / dx)));
  }
  function navigate(i: number) {
    const closest = Math.max(0, Math.min(n - 1, i));
    setOver(closest);
    select(points[closest]);
  }
  const id = 'fill-' + m;
  return (
    <figure className="plot-area" ref={box} aria-label="Динамика по торговым сессиям">
      <svg
        viewBox={`0 0 ${w} ${h}`}
        width="100%"
        height="100%"
        role="slider"
        tabIndex={0}
        aria-label={tabs[m] + '. Выберите дату стрелками'}
        aria-valuemin={1}
        aria-valuemax={n}
        aria-valuenow={index + 1}
        aria-valuetext={day(selected.date, true) + ' · ' + measureText(selected, m)}
        onKeyDown={(e) => {
          if (!['ArrowLeft', 'ArrowRight', 'Home', 'End', 'Escape'].includes(e.key)) return;
          e.preventDefault();
          e.stopPropagation();
          if (e.key === 'Escape') {
            setOver(null);
            return;
          }
          navigate(
            e.key === 'End' ? n - 1 : e.key === 'Home' ? 0 : index + (e.key === 'ArrowRight' ? 1 : -1),
          );
        }}
        onPointerMove={(e) => {
          if (e.pointerType !== 'touch' || e.buttons) setOver(fromX(e));
        }}
        onClick={(e) => select(points[fromX(e)])}
        onBlur={() => setOver(null)}
        onPointerLeave={() => setOver(null)}
      >
        <defs>
          <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
            <stop offset="0" stopColor="var(--plot-green)" stopOpacity=".20" />
            <stop offset=".95" stopColor="var(--plot-green)" stopOpacity=".015" />
          </linearGradient>
        </defs>
        <g className="axis" fontSize={countY}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={pad} x2={end + 3} y1={y(t)} y2={y(t)} stroke="var(--rule)" strokeDasharray="3 4" />
              {Math.abs(y(t) - lineY) > 18 && (
                <text x={w - 5} y={y(t) + 4} textAnchor="end">
                  {m === 'close' ? num(t, t % 1 ? 1 : 0) : pct(t, step < 1 ? 2 : 0)}
                </text>
              )}
            </g>
          ))}
          {dateSlots.map((i, k) => (
            <text
              key={i}
              x={x(i)}
              y={h - 5}
              textAnchor={
                n === 1 ? 'middle' : k === 0 ? 'start' : k === dateSlots.length - 1 ? 'end' : 'middle'
              }
            >
              {labelDate(points[i].date, n)}
            </text>
          ))}
        </g>
        {m === 'up' && (
          <line x1={pad} x2={end} y1={y(50)} y2={y(50)} stroke="var(--muted)" strokeDasharray="4 4" />
        )}
        {line && (
          <path
            d={path + ' L' + x(n - 1) + ' ' + bottom + ' L' + x(0) + ' ' + bottom + ' Z'}
            fill={'url(#' + id + ')'}
          />
        )}
        {m === 'volatility' && (
          <path
            d={series((r) => r.actual)}
            fill="none"
            stroke="var(--ink)"
            strokeWidth="1.8"
            strokeLinejoin="round"
          />
        )}
        {m === 'up' &&
          points.map((r, i) =>
            r.change === null || !r.odds ? null : (
              <circle
                key={i}
                cx={x(i)}
                cy={y(r.change > 0 ? 100 : 0)}
                r={n > 150 ? 1.7 : 3}
                fill={r.change > 0 ? 'var(--plot-green)' : 'var(--down)'}
              />
            ),
          )}
        {sticks ? (
          points.map((r, i) => {
            if (r.open === null || r.high === null || r.low === null)
              return <circle key={r.date} cx={x(i)} cy={y(r.close)} r={3} fill="var(--plot-green)" />;
            const color = r.open <= r.close ? 'var(--plot-green)' : 'var(--down)';
            return (
              <g key={r.date} fill={color} stroke={color}>
                <line x1={x(i)} x2={x(i)} y1={y(r.low)} y2={y(r.high)} />
                <rect
                  x={x(i) - candleW / 2}
                  y={Math.min(y(r.open), y(r.close))}
                  width={candleW}
                  height={Math.max(1, Math.abs(y(r.open) - y(r.close)))}
                  strokeWidth={0}
                  rx={1}
                />
              </g>
            );
          })
        ) : (
          <path
            d={path}
            fill="none"
            stroke="var(--plot-green)"
            strokeWidth={small || n > 150 ? 1.65 : 2.4}
            strokeDasharray={m === 'volatility' ? '6 4' : undefined}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        )}
        {line &&
          n > 8 &&
          !small &&
          over === null &&
          [high, low].map((extreme, slot) => {
            const i = values.indexOf(extreme);
            if (i === pointer || high === low) return null;
            return (
              <g key={slot} fill="var(--muted)">
                <circle
                  cx={x(i)}
                  cy={y(extreme)}
                  r={3.25}
                  fill="var(--sheet)"
                  stroke="var(--plot-green)"
                  strokeWidth={1.6}
                />
                <text
                  x={x(i)}
                  y={y(extreme) + (slot === 0 ? -11 : 18)}
                  textAnchor={x(i) < 48 ? 'start' : x(i) > end - 48 ? 'end' : 'middle'}
                  fontSize={12}
                  fontWeight={560}
                  stroke="var(--sheet)"
                  strokeWidth={3}
                  paintOrder="stroke"
                >
                  {num(extreme)}
                </text>
              </g>
            );
          })}
        {focusValue !== null && (
          <line
            x1={pad}
            x2={w - tagW - 5}
            y1={lineY}
            y2={lineY}
            stroke="var(--plot-green)"
            strokeOpacity=".6"
            strokeDasharray="4 4"
          />
        )}
        {(over !== null || pointer !== n - 1) && (
          <line x1={gx} x2={gx} y1={top - 3} y2={bottom} stroke="var(--muted)" strokeDasharray="3 3" />
        )}
        {focusValue !== null && !sticks && (
          <g>
            <circle cx={gx} cy={lineY} r={10} fill="var(--plot-green)" opacity=".14" />
            <circle
              cx={gx}
              cy={lineY}
              r={4.9}
              stroke="var(--sheet)"
              strokeWidth={2}
              fill="var(--plot-green)"
            />
          </g>
        )}
        {focusValue !== null && (
          <g transform={`translate(${w - tagW},${lineY - 12})`}>
            <rect width={tagW} height={24} rx={5} fill="var(--strong)" />
            <text
              x={tagW / 2}
              y={16}
              textAnchor="middle"
              fontSize={small ? 11 : 13}
              fontWeight={650}
              fill="white"
            >
              {measureText(focused, m)}
            </text>
          </g>
        )}
      </svg>
      {over !== null && (
        <figcaption
          className="cross-tip"
          style={{
            left: gx > w * 0.54 ? Math.max(0, gx - 184) : Math.max(0, Math.min(w - 170, gx + 16)),
            top: lineY > h * 0.55 ? '6%' : '49%',
          }}
        >
          <time>{day(focused.date, true)}</time>
          <strong>{measureText(focused, m)}</strong>
          {m === 'up' && focused.experimental && <small>Эксперимент</small>}
          {m === 'close' ? (
            <small>
              {focused.previous === null
                ? 'Нет предыдущего закрытия'
                : 'За день ' + signed(delta(focused)!) + '%'}
            </small>
          ) : m === 'volatility' ? (
            <small>
              Факт {focused.actual === null ? 'ожидается' : pct(focused.actual)} · ориентир{' '}
              {pct(focused.baseline)}
            </small>
          ) : (
            <small>
              {focused.change === null ? 'Ожидаем закрытия' : 'Итог ' + signed(focused.change) + '%'}
            </small>
          )}
        </figcaption>
      )}
    </figure>
  );
}

export function MarketChart(props: ChartProps) {
  const {points, measure, setMeasure, selected, period, setPeriod, candles, setCandles} = props;
  const {hasDirection} = useMarket();
  const [full, setFull] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (full) dialog.current?.showModal();
  }, [full]);
  const a = points[0],
    b = points.at(-1)!;
  const diff = 100 * (b.close / a.close - 1);
  const content = (
    <>
      <header className="chart-head">
        <nav className="indicators" aria-label="Показатель графика">
          {(Object.keys(tabs) as Measure[])
            .filter((k) => hasDirection || k !== 'up')
            .map((k) => (
              <button key={k} aria-pressed={measure === k} onClick={() => setMeasure(k)}>
                {tabs[k]}
              </button>
            ))}
        </nav>
        <aside className="tools">
          <nav className="seg" aria-label="Период">
            {periods.map((p) => (
              <button key={p} aria-pressed={period === p} onClick={() => setPeriod(p)}>
                {p}
              </button>
            ))}
          </nav>
          {measure === 'close' && (
            <nav className="chart-style" aria-label="Стиль графика">
              <button
                title="Линия"
                aria-label="Линия"
                aria-pressed={!candles}
                onClick={() => setCandles(false)}
              >
                <ChartLine />
              </button>
              <button
                title="Свечи"
                aria-label="Свечи"
                aria-pressed={candles}
                onClick={() => setCandles(true)}
              >
                <ChartCandlestick />
              </button>
            </nav>
          )}
          <button
            className="square"
            title="Скачать CSV"
            aria-label="Скачать CSV за период"
            onClick={() => csv(points)}
          >
            <Download />
          </button>
          <button
            className="square"
            title={full ? 'Свернуть' : 'На весь экран'}
            aria-label={full ? 'Свернуть' : 'На весь экран'}
            onClick={() => (full ? dialog.current?.close() : setFull(true))}
          >
            {full ? <Minimize2 /> : <Maximize2 />}
          </button>
        </aside>
      </header>
      <section className="plot-caption">
        {measure === 'close' ? (
          <>
            <p>
              Пункты <b className={diff >= 0 ? 'positive' : 'negative'}>{signed(diff)}% за период</b>
            </p>
            <time>
              {day(a.date)} — {day(b.date, true)}
            </time>
          </>
        ) : measure === 'volatility' ? (
          <>
            <p>
              За сессию <strong className="pred-key">Прогноз</strong>
              <strong className="fact-key">Факт</strong>
            </p>
            <time>Горизонт · 5 сессий</time>
          </>
        ) : (
          <>
            <p>
              Вероятность роста <strong className="pos-key">Рост</strong>
              <strong className="neg-key">Без роста</strong>
            </p>
            <time>К пятому закрытию</time>
          </>
        )}
      </section>
      {measure !== 'close' && !points.some((r) => (measure === 'up' ? r.odds : r.volatility !== null)) ? (
        <p className="plot-empty">За этот период нет прогнозов. Выберите более длинный период.</p>
      ) : (
        <Plot {...props} />
      )}
      <footer className="chart-summary" aria-live="polite">
        <time>{day(selected.date, true)}</time>
        {measure === 'close' ? (
          <>
            <p>
              Открытие <b>{num(selected.open)}</b>
            </p>
            <p>
              Максимум <b>{num(selected.high)}</b>
            </p>
            <p>
              Минимум <b>{num(selected.low)}</b>
            </p>
            <p>
              Закрытие <b>{num(selected.close)}</b>
            </p>
          </>
        ) : measure === 'volatility' ? (
          <>
            <p>
              Прогноз <b>{pct(selected.volatility)}</b>
            </p>
            <p>
              Ориентир <b>{pct(selected.baseline)}</b>
            </p>
            <p>
              Факт <b>{selected.actual === null ? 'Ожидается' : pct(selected.actual)}</b>
            </p>
          </>
        ) : (
          <>
            <p>
              Рост <b>{odds(selected)[0]}</b>
            </p>
            <p>
              Снижение <b>{odds(selected)[1]}</b>
            </p>
            <p>
              Факт <b>{selected.change === null ? 'Ожидается' : signed(selected.change) + '%'}</b>
            </p>
            {selected.experimental && <small>Эксперимент</small>}
          </>
        )}
      </footer>
    </>
  );
  return (
    <article className="chart-panel sheet" aria-label="График торговых сессий">
      {full ? (
        <dialog
          className="chart-full"
          aria-label="График на весь экран"
          ref={dialog}
          onClose={() => setFull(false)}
        >
          {content}
        </dialog>
      ) : (
        content
      )}
    </article>
  );
}
