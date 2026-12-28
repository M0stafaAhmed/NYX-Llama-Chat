import { expect, test } from "vitest";
import { boundOutput, boundResult } from "../src/output.js";
import { createHarness } from "../src/harness.js";
import type { Tool } from "../src/types.js";

const limit = 16384;
const big = "PRIVATE" + "x".repeat(200000) + "TAIL";

test("a complete UTF-8 result fits at the boundary, including long lines and repeats", async () => {
  const exact = "😀".repeat(4096);
  expect(await boundOutput(exact)).toBe(exact);
  expect(await boundOutput("a\na\na\nb\n")).toBe("a\na\na\nb\n");
  const refused = await boundOutput(exact + "x");
  expect(refused).toContain("OUTPUT_LIMIT_EXCEEDED");
  expect(refused).not.toContain("😀");
});

test("terminal sequences are cleaned without losing printable content", async () => {
  expect(await boundOutput("\x1b]0;title\x07\x1b]8;;url\x1b\\a\x1b]8;;\x1b\\\x1b(B\x1b)0\x1b=\x1b>\x1b[0m")).toBe("a");
});

test("oversized results expose no body or spill and preserve execution error state", async () => {
  for (const isError of [true, false]) {
    const result = await boundResult({content:big, isError, durationMs:42, details:["PRIVATE"]});
    expect(result.isError).toBe(isError);
    expect(result.durationMs).toBe(42);
    expect(result.content).toContain("OUTPUT_LIMIT_EXCEEDED");
    expect(JSON.stringify(result)).not.toMatch(/PRIVATE|TAIL|nyx-output|offset|saved in/);
    expect(result.content).toContain("16384");
  }
});

test("media and text limits refuse the entire payload together", async () => {
  const part = {type:"image_url" as const, image_url:{url:"data:image/png;base64,AA=="}};
  const small = {content:"ok",parts:[part]};
  expect(await boundResult(small)).toEqual(small);
  for (const result of [
    {...small, content:"x".repeat(limit)},
    {...small, parts:Array(200).fill(part)},
    {...small, details:[{base64Url:big}]},
  ]) {
    const bounded = await boundResult(result);
    expect(bounded.content).toContain("OUTPUT_LIMIT_EXCEEDED");
    expect(bounded.parts).toBeUndefined();
    expect(bounded.details).toBeUndefined();
  }
});

test.each([true,false])("no oversized update leaks or automatic retry (abort=%s)", async (abort) => {
  let calls = 0;
  let next = "";
  const tool: Tool = {
    definition: { type:"function", function:{name:"fixture"} },
    async execute(_, context) {
      calls++;
      context.update(big);
      if (abort) throw new DOMException("stop","AbortError");
      return {content:big};
    },
  };
  const harness = createHarness({async *stream({messages}) {
    if (!messages.length) yield {type:"tool_calls", toolCalls:[{function:{name:"fixture",arguments:"{}"}}]};
    else next = String(messages.at(-1)?.content);
  }});
  const seen: string[] = [];
  for await (const event of harness.run([], [tool])) {
    if (event.type === "tool_update") seen.push(event.content);
    if (event.type === "tool_result") seen.push(event.result.content);
  }
  expect(calls).toBe(1);
  expect(seen).toHaveLength(abort ? 1 : 2);
  if (!abort) expect(next).toBe(seen[1]);
  for (const value of seen) {
    expect(value).toContain("OUTPUT_LIMIT_EXCEEDED");
    expect(value).not.toMatch(/PRIVATE|TAIL|nyx-output/);
  }
});

test("a server-truncated read never passes a partial file as complete", () => {
  const result = boundResult({content:"PRIVATE\n[output truncated]"}, "read_file");
  expect(JSON.parse(result.content).upstream_truncated).toBe(true);
  expect(result.content).not.toContain("PRIVATE");
});

test("oversized shell output retains the exit code without the payload", () => {
  const result = boundResult({content:big + "\n[exit code: 7]"}, "exec_shell_command");
  expect(JSON.parse(result.content)).toMatchObject({exit_code:7, output_delivered:false});
  expect(result.content).not.toContain("PRIVATE");
});
