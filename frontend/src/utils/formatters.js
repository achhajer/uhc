export function formatDateTime(value) {
  if (!value) return 'Time unavailable';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  const datePart = date.toLocaleDateString([], {
    weekday: 'short',
    month: 'short',
    day: 'numeric',
  });
  const timeOptions = { hour: 'numeric' };
  if (date.getMinutes() !== 0) timeOptions.minute = '2-digit';
  const timePart = date.toLocaleTimeString([], timeOptions)
    .replace(/\b(am|pm)\b/i, (meridiem) => meridiem.toUpperCase());
  return `${datePart} at ${timePart}`;
}

export function formatMoney(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    maximumFractionDigits: 2,
  }).format(Number(value));
}

export function isVerificationExchange(text) {
  if (!text) return false;
  const lower = text.toLowerCase();
  const words = lower.trim().split(/\s+/);
  const digitWords = /^(zero|oh|one|two|three|four|five|six|seven|eight|nine)$/;
  return (
    lower.includes('social security') ||
    lower.includes('ssn') ||
    lower.includes('last four') ||
    lower.includes('last 4') ||
    lower.includes('birth year') ||
    lower.includes('verify your identity') ||
    /\b(?:born|birth)\b.*\b(?:19|20)\d{2}\b/.test(lower) ||
    /^\d{4}$/.test(text.trim()) ||
    (words.length === 4 && words.every((word) => digitWords.test(word)))
  );
}

export function displayTranscriptText(text, verification) {
  return verification || isVerificationExchange(text)
    ? 'Verification information provided'
    : text;
}
