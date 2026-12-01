// Run the JavaScript-vs-Python parity checks under Node (used by CI):  node web/test/run_node.mjs
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { runParity } from "../js/selftest.js";

const here = dirname(fileURLToPath(import.meta.url));
const P = JSON.parse(readFileSync(join(here, "..", "data", "parity.json"), "utf8"));
const R = runParity(P);
let fail = 0;
for (const r of R) {
  if (!r.ok) fail++;
  console.log(`${r.ok ? "pass" : "FAIL"}  ${r.name}  (${r.detail})`);
}
console.log(`${R.length - fail} of ${R.length} parity checks pass`);
process.exit(fail ? 1 : 0);
