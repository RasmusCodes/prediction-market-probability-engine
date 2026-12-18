// What the host page provides as globals: pmpe.js (window.PMPE), the results bundle data/terminal_data.js
// (window.PMPE_DATA), and Plotly and KaTeX from their CDN builds. The terminal checks each one when it needs it and
// falls back to text and tables when Plotly or KaTeX did not load.

interface PlotlyClickEvent { points?: { x?: unknown; pointIndex?: number }[] }

interface PlotlyGraphDiv extends HTMLDivElement {
  on?: (event: string, handler: (ev: PlotlyClickEvent) => void) => void;
  __peClick?: boolean;
}

interface PlotlyStatic {
  react(el: HTMLElement, data: object[], layout: object, config?: object): Promise<unknown>;
  purge?(el: HTMLElement): void;
}

interface KatexStatic {
  render(src: string, el: HTMLElement, options?: object): void;
}

interface Window {
  PMPE?: import("../engine").Pmpe;
  PMPE_DATA?: import("../types").Bundle;
  Plotly?: PlotlyStatic;
  katex?: KatexStatic;
}
