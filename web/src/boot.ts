// Start-up, before React is needed: check that pmpe.js and the results bundle loaded, start fetching the live ledger
// and the live Polymarket comparison at once (each falls back to the bundle after 6 seconds or on any failure), and
// render the terminal when those answers and the React files are both in.
import { esc } from "./format";
import { LiveLedger, LiveVenues, failed, liveLedger, liveVenues, timeout } from "./live";
import type { Pmpe } from "./engine";
import type { Bundle } from "./types";

export type Run = (host: HTMLElement, P: Pmpe, D: Bundle, LIVE: LiveLedger, VLIVE: LiveVenues) => void;

export function boot(host: HTMLElement, vendor: () => Promise<void>, app: () => { run: Run }): void {
  const P = window.PMPE, D = window.PMPE_DATA;
  if (!P || !D) {
    host.innerHTML = '<p class="pe-error">The terminal could not start: ' + (P ? "the results bundle (data/terminal_data.js)" : "pmpe.js") + " did not load.</p>";
    return;
  }
  const venuesP: Promise<LiveVenues> = Promise.race([liveVenues(), timeout(6000)]).catch(failed);
  const liveP: Promise<[LiveLedger, LiveVenues]> = Promise.race([liveLedger(D.ledger || {}), timeout(6000)])
    .then((L) => venuesP.then((VL): [LiveLedger, LiveVenues] => [L, VL]), (e) => venuesP.then((VL): [LiveLedger, LiveVenues] => [failed(e), VL]));
  Promise.all([liveP, vendor()]).then(([[L, VL]]) => app().run(host, P, D, L, VL)).catch((e: Error) => {
    console.error(e);
    host.innerHTML = `<p class="pe-error">The terminal could not start: ${esc(e.message)}.</p>`;
  });
}
