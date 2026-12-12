import React, {useEffect, useRef, useState} from 'react';
import {oddsLabels} from './direction';
import type {HistoryPoint} from './dashboard';
import {day, number, percent} from './format';

type PlotEvent = {points: {x: string}[]};
type PlotNode = HTMLElement & {on: (event: string, listener: (event: PlotEvent) => void) => void};
type Plotly = {
  react: (element: HTMLElement, data: object[], layout: object, config: object) => Promise<PlotNode>;
  relayout: (element: HTMLElement, changes: object) => void;
  purge: (element: HTMLElement) => void;
};

declare global {
  interface Window {
    Plotly?: Plotly;
  }
}

let scriptLoad: Promise<Plotly> | undefined;
function loadPlotly() {
  scriptLoad ??= new Promise<Plotly>((resolve, reject) => {
    const script = document.createElement('script');
    script.src = '/assets/plotly.js';
    const failed = () => {
      scriptLoad = undefined;
      script.remove();
      reject(new Error('Plotly load failed'));
    };
    script.onload = () => (window.Plotly ? resolve(window.Plotly) : failed());
    script.onerror = failed;
    document.head.append(script);
  });
  return scriptLoad;
}

const series = [
  {field: 'target_pct', label: 'Факт', color: '--chart-actual', dash: 'solid'},
  {field: 'prediction_pct', label: 'Прогноз', color: '--color-accent', dash: 'dash'},
  {field: 'baseline_pct', label: 'Ориентир', color: '--chart-baseline', dash: 'dot'},
] as const;

export function HistoryChart({
  rows,
  selected,
  onSelect,
  event,
}: {
  event?: 'p_up' | 'p_down';
  rows: HistoryPoint[];
  selected: string;
  onSelect: (date: string) => void;
}) {
  const ref = useRef<HTMLElement>(null);
  const selectRef = useRef(onSelect);
  selectRef.current = onSelect;
  const [plotly, setPlotly] = useState<Plotly>();
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    loadPlotly().then(
      (library) => {
        if (active) setPlotly(library);
      },
      () => {
        if (active) setFailed(true);
      },
    );
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const element = ref.current;
    return () => {
      if (plotly && element) plotly.purge(element);
    };
  }, [plotly]);

  useEffect(() => {
    const element = ref.current;
    if (!element || !plotly) return;
    let active = true;
    const style = getComputedStyle(element);
    const color = (token: string) => style.getPropertyValue(token).trim();
    const customdata = rows.map((point) => [
      day(point.as_of_date),
      percent(point.prediction_pct),
      percent(point.target_pct),
      point.target_end ? day(point.target_end) : 'Ожидает',
      point.target_pct === null ? '—' : `${number(Math.abs(point.prediction_pct - point.target_pct))} п. п.`,
      percent(point.baseline_pct),
      (point.outcome?.actual_return_pct && point.outcome.actual_return_pct > 0 ? '+' : '') +
        percent(point.outcome?.actual_return_pct),
      event && point.outcome ? oddsLabels(point.outcome)[event === 'p_up' ? 0 : 1] : '',
    ]);
    const points = rows.map((point) => point.as_of_date);
    const markerSizes = points.map((point) => (point === selected ? 7 : 0));
    const traces = series
      .filter((item) => !event || item.field !== 'baseline_pct')
      .map((item) => ({
        x: points,
        y: rows.map((point) => {
          if (!event || !point.outcome) return point[item.field];
          if (item.field === 'prediction_pct') return point.outcome[event] * 100;
          const actual = point.outcome.actual_return_pct;
          if (actual == null) return null;
          return (event === 'p_up' ? actual > 0 : actual < 0) ? 100 : 0;
        }),
        customdata,
        name: event && item.field === 'prediction_pct' ? 'Вероятность' : item.label,
        type: 'scatter',
        mode: event && item.field === 'target_pct' ? 'markers' : 'lines+markers',
        marker: {
          size: event && item.field === 'target_pct' ? markerSizes.map((v) => v || 4) : markerSizes,
          line: {width: 0},
        },
        line: {color: color(item.color), dash: item.dash, width: 2},
        visible: item.field === 'baseline_pct' ? 'legendonly' : true,
        hovertemplate: event
          ? '<b>%{customdata[0]}</b><br>Вероятность %{customdata[7]}<br>Изменение %{customdata[6]}<br>Пятое закрытие %{customdata[3]}<extra></extra>'
          : '<b>%{customdata[0]}</b><br>Прогноз %{customdata[1]}<br>Факт %{customdata[2]}' +
            '<br>Пятое закрытие %{customdata[3]}<br>Ориентир %{customdata[5]}<br>Ошибка %{customdata[4]}<extra></extra>',
      }));
    void plotly
      .react(
        element,
        traces,
        {
          autosize: true,
          margin: {l: 52, r: 32, t: 58, b: 46, autoexpand: false},
          paper_bgcolor: 'transparent',
          plot_bgcolor: 'transparent',
          font: {family: 'Source Sans 3, sans-serif', size: 14, color: color('--color-text-secondary')},
          separators: ', ',
          hoverlabel: {
            bgcolor: color('--report-masthead'),
            bordercolor: color('--report-highlight'),
            font: {family: 'Source Sans 3, sans-serif', size: 14, color: color('--report-masthead-ink')},
            align: 'left',
          },
          showlegend: true,
          hovermode: 'closest',
          dragmode: window.matchMedia('(pointer: coarse)').matches ? false : 'zoom',
          uirevision: [event, points[0], points.at(-1), rows[0].model_version].join('/'),
          legend: {orientation: 'h', x: 0, xref: 'container', y: 1, yref: 'container', yanchor: 'top'},
          xaxis: {
            type: 'date',
            tickformat: '%d.%m',
            tickformatstops: [{dtickrange: ['M1', null], value: '%m.%y'}],
            tickangle: 0,
            ticklabelstandoff: 9,
            showgrid: false,
            fixedrange: false,
          },
          yaxis: {
            range: event ? [0, 100] : undefined,
            ticksuffix: '%',
            ticklabelstandoff: 5,
            rangemode: 'tozero',
            fixedrange: true,
            gridcolor: color('--color-border'),
            zerolinecolor: color('--color-border'),
          },
          shapes: [
            {
              type: 'line',
              x0: selected,
              x1: selected,
              y0: 0,
              y1: 1,
              yref: 'paper',
              line: {width: 1, dash: 'dot', color: color('--chart-baseline')},
            },
          ],
        },
        {responsive: true, displayModeBar: false, displaylogo: false},
      )
      .then((node) => {
        if (!active) return;
        setReady(true);
        if (element.dataset.clickReady) return;
        node.on('plotly_click', (event) => selectRef.current(event.points[0].x.slice(0, 10)));
        element.dataset.clickReady = 'true';
      })
      .catch(() => {
        if (active) setFailed(true);
      });
    function reset() {
      if (element && plotly) plotly.relayout(element, {'xaxis.autorange': true});
    }
    window.addEventListener('imoex-reset', reset);
    return () => {
      active = false;
      window.removeEventListener('imoex-reset', reset);
    };
  }, [rows, selected, onSelect, plotly, event]);

  return (
    <figure
      className="history-figure"
      aria-label={event ? 'Вероятность и исход события' : 'График прогноза и фактической волатильности'}
    >
      {!ready && !failed && <p role="status">Загружаем график…</p>}
      {failed ? (
        <p role="status">График не загрузился. Выберите дату, чтобы посмотреть значения.</p>
      ) : (
        <section className="plot" ref={ref} />
      )}
    </figure>
  );
}
