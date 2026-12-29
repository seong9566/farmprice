// 파이썬이 만든 상태·난수·결과(parity.json)와 화면 계산식을 맞춰 본다: node parity.mjs parity.json
import fs from "node:fs";
import { onion, pork } from "./engine.js";
let worst = 0, n = 0;
for (const c of JSON.parse(fs.readFileSync(process.argv[2]))) {
  let i = 0;
  const r = (c.item === "onion" ? onion : pork)(c.state, c.params, c.horizon, c.paths, c.firms, () => c.normals[i++], c.shock);
  for (const [name, m] of Object.entries(c.result)) m.forEach((row, a) => row.forEach((v, t) => { worst = Math.max(worst, Math.abs(r[name][t][a] - v) / Math.max(1, Math.abs(v))); n++; }));
}
console.log(JSON.stringify({ values: n, worst }));
process.exit(worst < 1e-9 ? 0 : 1);
