// Renders the terminal into the host element once the data is in (see boot.ts).
import React from "react";
import { createRoot } from "react-dom/client";
import { App } from "./app";
import { setRoot } from "./charts";
import { esc } from "./format";
import { ModelCtx, buildModel } from "./model";
import type { Run } from "./boot";
import { Boundary } from "./ui";

export const run: Run = (host, P, D, LIVE, VLIVE) => {
  try {
    const model = buildModel(P, D, LIVE, VLIVE, host.getAttribute("data-base") || "./");
    setRoot(host);
    host.innerHTML = "";
    createRoot(host).render(
      <ModelCtx.Provider value={model}>
        <Boundary prefix="The terminal could not start: "><App /></Boundary>
      </ModelCtx.Provider>,
    );
  } catch (e) {
    console.error(e);
    host.innerHTML = `<p class="pe-error">The terminal could not start: ${esc((e as Error).message)}</p>`;
  }
};
