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
  data: {status: 'iss', latest_date: forecast.as_of_date, updated_at: '2026-12-04T20:00:00Z'},
  offline: false,
  model_version: '0f87825a829cbb16',
  method: 'ridge',
  history,
  metrics: [{method: 'ridge', rows: 479, mae_pp: 0.421, bias_pp: -0.073}],
  direction,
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
