/** Live local time in the profile's time zone, updated on each new minute. */
import { getLocale, onLanguageChange } from "./i18n.js";

/**
 * @param {HTMLTimeElement[]} elements
 * @param {{ timeZone: string, timeZoneLabel: string }} options
 */
export function initClocks(elements, { timeZone, timeZoneLabel }) {
  if (!elements.length) return;

  let formatter;

  const createFormatter = () =>
    new Intl.DateTimeFormat(getLocale(), {
      hour: "2-digit",
      minute: "2-digit",
      hourCycle: "h23",
      timeZone,
    });

  const render = () => {
    const now = new Date();
    const text = `${formatter.format(now)} ${timeZoneLabel}`;
    elements.forEach((element) => {
      element.textContent = text;
      element.dateTime = now.toISOString();
    });
  };

  const scheduleNextMinute = () => {
    const msUntilNextMinute = 60_000 - (Date.now() % 60_000);
    window.setTimeout(() => {
      render();
      scheduleNextMinute();
    }, msUntilNextMinute + 50);
  };

  formatter = createFormatter();
  render();
  scheduleNextMinute();

  onLanguageChange(() => {
    formatter = createFormatter();
    render();
  });
}
