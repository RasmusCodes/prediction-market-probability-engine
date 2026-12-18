// Live data from the public repository. The bundle holds a snapshot of the forecast ledger, while a scheduled job keeps
// appending forecast and resolution records to ledger/forecasts.jsonl. Fetch that file, recompute every record's
// SHA-256 from its raw line, check the anchored heads, and require the bundled snapshot to be an unchanged prefix. The
// live copy is used only if all of that holds; otherwise (offline, GitHub unreachable, any check failing) the terminal
// starts with the snapshot and says why. The same job rewrites results/venues/ledger_polymarket.csv (Polymarket's price
// for each ledger forecast's proposition, study V matching); it is fetched alongside, with the bundled copy as fallback.
import type { Ledger, LedgerRecord, VenueRow } from "./types";

export const RAW = "https://raw.githubusercontent.com/RasmusCodes/prediction-market-probability-engine/main/ledger/";
const RAW_V = "https://raw.githubusercontent.com/RasmusCodes/prediction-market-probability-engine/main/results/venues/";

export interface LiveLedger {
  ok: boolean; error?: string; records?: LedgerRecord[]; n?: number; hashOk?: number; badHash?: number[]; prefix?: boolean; snapN?: number;
  anchors?: number; anchorsInCopy?: number; anchorsOk?: number; fetched?: string;
}
export interface LiveVenues { ok: boolean; error?: string; rows?: VenueRow[]; fetched?: string }

const hex = (buf: ArrayBuffer): string => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");

/** The canonical body the hash covers: the raw line without its own "hash" member. */
export function unhashed(line: string, h: string): string {
  const a = '"hash":"' + h + '",', b = ',"hash":"' + h + '"';
  return line.includes(a) ? line.replace(a, "") : line.replace(b, "");
}

// The DOM typings promise these; old browsers may not have them.
const may = window as unknown as { fetch?: unknown; crypto?: { subtle?: unknown }; TextEncoder?: unknown };

export async function liveLedger(snapshot: Ledger): Promise<LiveLedger> {
  if (!(may.fetch && may.crypto && may.crypto.subtle && may.TextEncoder)) throw new Error("this browser cannot fetch and hash");
  const fetchText = (f: string): Promise<string> => fetch(RAW + f, { cache: "no-cache" }).then((r) => {
    if (!r.ok) throw new Error(`${f} returned HTTP ${r.status}`);
    return r.text();
  });
  const [text, anchorsMd] = await Promise.all([fetchText("forecasts.jsonl"), fetchText("ANCHORS.md").catch(() => "")]);
  const lines = text.split(/\r?\n/).filter((s) => s.trim());
  const records = lines.map((s) => JSON.parse(s) as LedgerRecord);
  const enc = new TextEncoder();
  const digests = await Promise.all(lines.map((s, i) => window.crypto.subtle.digest("SHA-256", enc.encode(unhashed(s, records[i].hash)))));
  const badHash = records.filter((r, i) => hex(digests[i]) !== r.hash).map((r) => r.seq);
  const snap = (snapshot.records || []).slice().sort((a, b) => a.seq - b.seq);
  const prefix = snap.length <= records.length && snap.every((r, i) => records[i].hash === r.hash);
  const anchors: { t: string; seq: number; h: string }[] = [];
  anchorsMd.replace(/\|\s*(\S+Z)\s*\|\s*(\d+)\s*\|\s*`([0-9a-f]{64})`\s*\|/g, (m: string, t: string, s: string, h: string) => {
    anchors.push({ t, seq: +s, h });
    return m;
  });
  const inCopy = anchors.filter((a) => a.seq < records.length);
  const out: LiveLedger = {
    ok: false, records, n: records.length, hashOk: records.length - badHash.length, badHash, prefix, snapN: snap.length,
    anchors: anchors.length, anchorsInCopy: inCopy.length, anchorsOk: inCopy.filter((a) => records[a.seq].hash === a.h).length,
    fetched: new Date().toISOString().slice(0, 19) + "Z",
  };
  out.ok = !badHash.length && prefix && out.anchorsOk === out.anchorsInCopy;
  if (!out.ok) {
    out.error = badHash.length ? `${badHash.length} record hashes do not match their content`
      : !prefix ? "it does not extend the bundled snapshot unchanged" : "an anchored head hash does not match";
  }
  return out;
}

/** RFC 4180: quoted fields may hold commas, doubled quotes and line breaks. */
export function parseCSV(text: string): { head: string[]; rows: Record<string, string | null>[] } {
  const rows: string[][] = [];
  let row: string[] = [], cell = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c !== '"') cell += c;
      else if (text[i + 1] === '"') { cell += '"'; i++; } else quoted = false;
    } else if (c === '"') quoted = true;
    else if (c === ",") { row.push(cell); cell = ""; }
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(cell); rows.push(row); row = []; cell = "";
    } else cell += c;
  }
  if (cell !== "" || row.length) { row.push(cell); rows.push(row); }
  const [head, ...body] = rows.filter((r) => r.length > 1 || r[0] !== "");
  return { head: head || [], rows: body.map((r) => Object.fromEntries((head || []).map((k, j) => [k, r[j] == null || r[j] === "" ? null : r[j]]))) };
}

export async function liveVenues(): Promise<LiveVenues> {
  if (!may.fetch) throw new Error("this browser cannot fetch");
  const r = await fetch(RAW_V + "ledger_polymarket.csv", { cache: "no-cache" });
  if (!r.ok) throw new Error(`ledger_polymarket.csv returned HTTP ${r.status}`);
  const { head, rows } = parseCSV(await r.text());
  if (!["seq", "match", "union", "poly_status", "p_poly"].every((k) => head.includes(k))) throw new Error("ledger_polymarket.csv has unexpected columns");
  const out = rows as Record<string, unknown>[];
  out.forEach((o) => ["seq", "p_poly", "p_poly_raw", "bracket_sum", "poly_age_h"].forEach((k) => {
    if (o[k] != null) { const x = Number(o[k]); o[k] = isFinite(x) ? x : null; }
  }));
  return { ok: true, rows: out as VenueRow[], fetched: new Date().toISOString().slice(0, 19) + "Z" };
}

export const timeout = (ms: number): Promise<never> =>
  new Promise((resolve, reject) => setTimeout(() => reject(new Error(`no answer from GitHub within ${ms / 1000} s`)), ms));

export const failed = (e: unknown): { ok: false; error: string } =>
  ({ ok: false, error: String((e && (e as Error).message) || e) });
