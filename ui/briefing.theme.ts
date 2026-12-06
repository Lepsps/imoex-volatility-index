import {defineTheme} from '@astryxdesign/core/theme';
import {neutralTheme} from '@astryxdesign/theme-neutral/built';

const typography = '"Source Sans 3", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';

const reportTokens = {
  '--report-page': '#f3f5f0',
  '--report-masthead': '#0c2527',
  '--report-masthead-ink': '#f2f7f4',
  '--report-masthead-muted': '#c2d3cd',
  '--report-masthead-line': '#45605d',
  '--report-sage': '#e4ede7',
  '--report-sage-ink': '#38554b',
  '--report-sage-rule': '#c8d9d0',
  '--report-sage-track': '#cbdcd2',
  '--report-highlight': '#78c5a8',
  '--report-radius': '1rem',
  '--report-control': '#69796f',
  '--report-error': '#903b2b',
  '--chart-actual': '#38453f',
  '--chart-baseline': '#63766f',
};

export const briefingTheme = defineTheme({
  name: 'imoex-briefing',
  extends: neutralTheme,
  tokens: {
    ...reportTokens,
    '--font-family-body': typography,
    '--font-family-heading': '"Adwaita Sans", ' + typography,
    '--color-background-surface': '#fffefa',
    '--color-border': '#d8e2da',
    '--color-text-primary': '#192b26',
    '--color-text-secondary': '#4a6056',
    '--color-accent': '#126951',
    '--color-on-accent': '#fffefa',
  },
});
