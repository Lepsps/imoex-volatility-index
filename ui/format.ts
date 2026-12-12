export const number = (value: number, digits = 2) =>
  value.toLocaleString('ru-RU', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });

export const percent = (value?: number | null, digits = 2) =>
  value == null ? '—' : `${number(value, digits)}%`;

export const day = (value: string) => value.split('-').reverse().join('.');

const moscow = new Intl.DateTimeFormat('ru-RU', {
  timeZone: 'Europe/Moscow',
  dateStyle: 'short',
  timeStyle: 'short',
});

export const timestamp = (value: string) => moscow.format(new Date(value));
