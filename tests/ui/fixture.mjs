import {readFileSync} from 'node:fs';
export const history = readFileSync('artifacts/test_predictions.csv', 'utf8')
  .trim()
  .split(/\r?\n/)
  .slice(1)
  .map((line) => {
    const [date, end, p, f, b] = line.split(',');
    return {as_of_date: date, target_end: end, prediction_pct: +p, target_pct: +f, baseline_pct: +b};
  });
const forecast = {
  as_of_date: '2026-12-04',
  prediction_pct: 1.18,
  baseline_pct: 1.27,
  historical_percentile: 70.76,
};
const direction = {
  as_of_date: forecast.as_of_date,
  horizon: 5,
  model_version: 'f'.repeat(16),
  reference_up: 0.53,
  reference_down: 0.47,
  p_up: 0.58,
  p_down: 0.4197,
  p_flat: 0.0003,
  thresholds: [{threshold_pct: 1, p_up_at_least_threshold: 0.34, p_down_at_least_threshold: null}],
};
export const fixture = {
  forecast,
  market: {
    today: '2026-12-12',
    expected_date: '2026-12-11',
    freshness: 'stale',
    prior_volatility: [0.55, 0.8, 1, 1.2],
    quotes: [
      {
        date: '2026-11-20',
        open: 2419.8,
        high: 2420,
        low: 2340.6,
        close: 2353.25,
        previous: 2417.7,
        sessions: ['2026-11-23', '2026-11-24', '2026-11-25', '2026-11-26', '2026-11-27'],
        change: -0.75,
        trailing: 1.8,
      },
      {
        date: '2026-11-27',
        open: 2343.68,
        high: 2377.3,
        low: 2329.32,
        close: 2366.53,
        previous: 2336.54,
        sessions: ['2026-11-30', '2026-12-01', '2026-12-02', '2026-12-03', '2026-12-04'],
        change: 0.7,
        trailing: 1.33,
      },
      {
        date: '2026-12-04',
        open: 2370,
        high: 2400,
        low: 2310,
        close: 2380,
        previous: 2360,
        sessions: ['2026-12-07', '2026-12-08', '2026-12-09', '2026-12-10', '2026-12-11'],
        change: null,
        trailing: 1.27,
      },
    ],
  },
  data: {status: 'iss', latest_date: forecast.as_of_date, updated_at: '2026-12-04T20:00:00Z'},
  offline: false,
  model_version: '0f87825a829cbb16',
  method: 'ridge',
  history,
  metrics: [{method: 'ridge', rows: 479, mae_pp: 0.421, bias_pp: -0.073}],
  direction,
  direction_experimental: true,
  direction_status: 'experimental',
  direction_published: [],
  direction_history: [
    {
      ...direction,
      as_of_date: '2026-11-20',
      actual_return_pct: -0.75,
      target_end: '2026-11-27',
      direction: 'down',
    },
  ],
  published: [
    {
      ...forecast,
      model_version: '9'.repeat(16),
      as_of_date: '2026-11-27',
      published_at_utc: '2026-11-27T18:00:00Z',
      target_pct: 1.27,
      target_end: '2026-12-04',
      completed: 5,
      evaluation_status: 'on_time',
    },
    {
      ...forecast,
      model_version: '0f87825a829cbb16',
      published_at_utc: '2026-12-04T18:00:00Z',
      target_pct: null,
      target_end: null,
      completed: 0,
      evaluation_status: 'pending',
    },
  ],
};
