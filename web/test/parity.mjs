// Node runner for CI:  node web/test/parity.mjs
import { createRequire } from "module";
import { readFileSync } from "fs";
import { dirname, join } from "path";
import { fileURLToPath } from "url";
const require = createRequire(import.meta.url);
const here = dirname(fileURLToPath(import.meta.url));
const P = require(join(here, "..", "pmpe.js"));
const { runParity } = require(join(here, "parity_core.js"));
const golden = JSON.parse(readFileSync(join(here, "golden.json"), "utf8"));
const res = runParity(P, golden);
console.log(`${res.passed}/${res.total} parity checks match the Python engine`);
for (const f of res.failures) console.log("FAIL", f.name, JSON.stringify(f.got), "expected", JSON.stringify(f.expected));
process.exit(res.failures.length ? 1 : 0);
