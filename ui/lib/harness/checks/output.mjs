import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile, unlink } from "node:fs/promises";
import { boundOutput } from "../dist/output.js";
import { createHarness } from "../dist/harness.js";

test("terminal escapes, repeats and code points", async () => {
  assert.equal(await boundOutput("\x1b[31ma\x1b[0m\na\na\nb\nb"), "a\n  [2 repeated lines]\nb\nb");
  assert.equal(await boundOutput("😀".repeat(2001)), "😀".repeat(2000) + " …");
});

const large = Array.from({length: 5000}, (_, i) => i + "😀".repeat(10)).join("\n");
test("spill failure still bounds multilingual text", async () => {
  const s = await boundOutput(large, async () => { throw Error("quota"); });
  assert.ok(Buffer.byteLength(s) <= 16384 && !s.includes("�"));
  assert.match(s, /4999.*\nCould not save/);
});

test("single line spill precedes shortening", async () => {
  let saved;
  const s = await boundOutput("a".repeat(200000), async text => { saved = text; return "file"; });
  assert.equal(saved.length, 200000);
  assert.ok(s.length < 2100);
});

test("tool event and subsequent inference share bounded text and preserve media", async () => {
  let seen, emitted;
  const part = {type:"image_url", image_url:{url:"data:image/png;base64,AA=="}};
  const harness = createHarness({async *stream({messages}) {
    if (!messages.length) yield {type:"tool_calls", toolCalls:[{function:{name:"fixture", arguments:"{}"}}]};
    else seen = messages.at(-1).content;
  }});
  const tool = {definition:{function:{name:"fixture"}}, execute:async () => ({content:large, parts:[part]})};
  for await (const event of harness.run([], [tool])) {
    if (event.type === "tool_result") emitted = event.result.content;
  }
  assert.equal(seen[0].text, emitted);
  assert.deepEqual(seen[1], part);
  assert.ok(Buffer.byteLength(emitted) <= 16384);
  const path = emitted.split("Full cleaned output saved in ")[1];
  try { assert.equal(await readFile(path, "utf8"), large); }
  finally { await unlink(path); }
});
