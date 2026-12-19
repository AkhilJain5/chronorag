// Runs the shared gold evaluation set against the JavaScript engine.
// Usage (from the repository root): node --test web/tests/engine.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const C = require("../js/engine.js");

const ROOT = path.resolve(__dirname, "..", "..");
const corpusDir = path.join(ROOT, "data", "corpus");
const files = fs.readdirSync(corpusDir).filter(f => f.endsWith(".md")).sort()
  .map(f => ({ name: f, raw: fs.readFileSync(path.join(corpusDir, f), "utf8") }));
const gold = fs.readFileSync(path.join(ROOT, "data", "eval", "gold.jsonl"), "utf8")
  .split("\n").filter(Boolean).map(JSON.parse);
const engine = C.Engine.fromRaw(files);
const TODAY = "2026-12-17";

test("corpus loads without errors", () => {
  assert.deepStrictEqual(engine.errors, []);
  assert.ok(engine.chunks.length > 20);
});

test("temporal parsing", () => {
  assert.strictEqual(C.parseTemporal("What was it in March 2024?", TODAY).as_of, "2024-03-31");
  assert.strictEqual(C.parseTemporal("What was it on 15 March 2024?", TODAY).as_of, "2024-03-15");
  assert.strictEqual(C.parseTemporal("What was it before July 2025?", TODAY).as_of, "2025-06-30");
  const d = C.parseTemporal("What changed between 2023 and August 2025?", TODAY);
  assert.strictEqual(d.mode, "diff");
  assert.deepStrictEqual(d.compare, ["2023-12-31", "2025-08-31"]);
});

test("amendment overrides the base section", () => {
  const a = engine.ask("Could I fly business class on a 9-hour flight in November 2024?", { today: TODAY });
  assert.match(a.answer, /suspended/);
  assert.ok(a.blocks.some(b => b.chunk.chunk_id === "travel-policy@v2#3.2" && b.status === "overridden"));
});

test("verifier catches a made-up number", () => {
  const a = engine.ask("What is the meal per diem?", { today: TODAY });
  const v = C.verify("The per diem is $95 per day [C1].", a.blocks);
  assert.strictEqual(v.ok, false);
  assert.deepStrictEqual(v.checks[0].missing, ["95"]);
});

for (const r of gold) {
  test(`gold: ${r.q}`, () => {
    const [res] = C.runEval(engine, [r], TODAY);
    assert.ok(res.pass, `failed checks ${JSON.stringify(res.checks)}\nanswer: ${res.answer.answer}`);
  });
}
