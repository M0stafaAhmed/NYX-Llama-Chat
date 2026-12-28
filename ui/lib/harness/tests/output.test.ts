import { test, expect, vi, afterEach } from "vitest";
import { readFile, unlink } from "node:fs/promises";
import { boundOutput, boundResult, readOutputResult } from "../src/output.js";
import { createHarness } from "../src/harness.js";
import type { Tool, Message } from "../src/types.js";

afterEach(() => vi.unstubAllGlobals());

const large = Array.from({length: 5000}, (_, i) => i + "😀".repeat(10)).join("\n");

test("abort leaves only a bounded, ANSI-free persisted update", async () => {
  const controller = new AbortController();
  const tool: Tool = {
    definition: { type: "function", function: { name: "exec_shell_command" } },
    async execute(_, context) {
      context.update("\x1b[31m" + large);
      throw new DOMException("stop", "AbortError");
    },
  };
  const harness = createHarness({ async *stream() {
    yield { type: "tool_calls", toolCalls: [{ function: {name:"exec_shell_command", arguments:"{}"} }] };
  }});
  let persisted = "";
  for await (const event of harness.run([], [tool], controller.signal)) {
    if (event.type === "tool_update") {
      persisted = event.content;
      controller.abort();
    }
    expect(event.type).not.toBe("tool_result");
  }
  expect(persisted.length).toBeGreaterThan(0);
  expect(Buffer.byteLength(persisted)).toBeLessThanOrEqual(16384);
  expect(persisted).not.toMatch(/\x1b|saved in|�/);
});

test("OSC, charset, keypad, CSI and Unicode lines", async () => {
  expect(await boundOutput("\x1b]0;title\x07\x1b]8;;url\x1b\\a\x1b]8;;\x1b\\\x1b(B\x1b)0\x1b=\x1b>\x1b[0m")).toBe("a");
  expect(await boundOutput("a\na\na\nb\nb")).toBe("a\n  [2 repeated lines]\nb\nb\n[4 bytes elided during compaction]");
  expect(await boundOutput("😀".repeat(2001))).toBe("😀".repeat(2000) + " …\n[4 bytes elided during compaction]");
});

test("spill threshold counts cleaned UTF-8 bytes before shortening", async () => {
  const save = vi.fn(async (_text: string) => "file");
  const edge = "😀".repeat(16384);
  await boundOutput("\x1b[31m" + edge.slice(2) + "abc", save);
  expect(save).not.toHaveBeenCalled();
  await boundOutput(edge, save);
  await boundOutput(edge + "a", save);
  expect(save.mock.calls).toEqual([[edge], [edge + "a"]]);
});

test("quota failure stays bounded and explains recovery", async () => {
  const result = await boundOutput(large, async () => { throw Error("quota"); });
  expect(Buffer.byteLength(result)).toBeLessThanOrEqual(16384);
  expect(result).toMatch(/4999.*\nCould not save/);
  expect(result).toMatch(/grep.*head.*tail/);
  expect(result).not.toContain("�");
});

test("result event and next inference share the same text and media", async () => {
  let seen: Message["content"];
  let emitted = "";
  const part = {type:"image_url" as const, image_url:{url:"data:image/png;base64,AA=="}};
  const harness = createHarness({async *stream({messages}) {
    if (!messages.length) yield {type:"tool_calls", toolCalls:[{function:{name:"fixture", arguments:"{}"}}]};
    else seen = messages.at(-1)!.content;
  }});
  const tool: Tool = {definition:{type:"function",function:{name:"fixture"}}, execute:async () => ({content:large, parts:[part]})};
  for await (const event of harness.run([], [tool])) {
    if (event.type === "tool_result") emitted = event.result.content;
  }
  expect(seen!).toEqual([{text:emitted,type:"text"},part]);
  expect(Buffer.byteLength(emitted) + Buffer.byteLength(JSON.stringify([part]))).toBeLessThanOrEqual(16384);
  const path = emitted.split("Full cleaned output saved in ")[1].split("\n")[0];
  try { expect(await readFile(path, "utf8")).toBe(large); }
  finally { await unlink(path); }
});

test("browser spills page through long lines, reject traversal and expire only NYX files", async () => {
  const { outputFile, outputReference, readOutputPage } = await import("../src/output.js");
  const stale = "nyx-" + crypto.randomUUID() + ".txt";
  const old = new File(["old"], stale, {lastModified: 0});
  const files = new Map([[stale, old], ["unrelated.txt", old]]);
  const directory = {
    keys: () => files.keys(),
    removeEntry: async (key: string) => files.delete(key),
    getFileHandle: async (name: string) => ({
      getFile: async () => files.get(name),
      createWritable: async () => ({
        write: async (text: string) => files.set(name, new File([text], name)),
        close: async () => {},
      }),
    }),
  };
  vi.stubGlobal("window", {});
  vi.stubGlobal("navigator", {storage: {getDirectory: async () => ({getDirectoryHandle: async () => directory})}});
  const body = "first\n" + "😀".repeat(20000) + "\nlast";
  const ref = outputReference(await boundOutput(body))!;
  expect(files.has(stale)).toBe(false);
  expect(files.has("unrelated.txt")).toBe(true);
  expect(await (await outputFile(ref)).text()).toBe(body);
  expect(await readOutputPage({path: "normal.txt"})).toBeUndefined();
  await expect(readOutputPage({path:"nyx-output://../secret"})).rejects.toThrow();
  expect(await readOutputPage({path: ref, start_line: 3, append_loc: true})).toBe("3→last");
  const page = await readOutputPage({path: ref, start_line: 2, end_line: 2});
  expect(Buffer.byteLength(page!)).toBeGreaterThan(16000);
  expect(Buffer.byteLength(page!)).toBeLessThanOrEqual(16384);
  expect(await readOutputPage({path:ref+"#grep=last", append_loc:true})).toBe("3→last");
  expect(await readOutputPage({path: ref + "#offset=19800", start_line: 2, end_line: 2})).toBe("😀".repeat(200));
  const range = {path:ref, start_line:2, end_line:2};
  let restored = "";
  for (let reads = 0; reads < 5; reads++) {
    const raw = await readOutputResult(range);
    const result = await boundResult(raw!);
    expect(Buffer.byteLength(result.content)).toBeLessThanOrEqual(16384);
    const [chunk, next] = result.content.split("\n[Next read_file path: ");
    restored += chunk;
    if (!next) break;
    range.path = next.split(" ")[0];
  }
  expect(restored === "😀".repeat(20000)).toBe(true);
  expect(await readOutputPage({path:ref,start_line:2,end_line:2})).toContain("#offset=");
  await expect(readOutputPage({path:ref+"#offset=-1"})).rejects.toThrow();
  const megabyte = "x".repeat(1048570) + "\nFOUND";
  const megRef = outputReference(await boundOutput(megabyte))!;
  expect(await readOutputPage({path:megRef+"#grep=FOUND"})).toBe("FOUND");
  expect(await readOutputPage({path:megRef,start_line:2,end_line:2})).toBe("FOUND");
  let path = megRef;
  let count = 0;
  let recovered = "";
  while (path && count < 66) {
    const page = await boundResult((await readOutputResult({path}))!);
    const [payload, link] = page.content.split("\n[Next read_file path: ");
    expect(Buffer.byteLength(page.content)).toBeLessThanOrEqual(16384);
    recovered += payload;
    path = link?.split(" ")[0];
    count++;
  }
  expect(count).toBe(65);
  expect(recovered === megabyte).toBe(true);
  files.delete((await outputFile(megRef)).name);
  files.set((await outputFile(ref)).name, old);
  await expect(outputFile(ref)).rejects.toThrow("expired");
  expect(files.size).toBe(1);
});

test("elided byte count excludes the warning, gap and UTF-8 boundary padding", async () => {
  const result = await boundOutput(large, null);
  const retained = result.slice(result.indexOf("\n")+1).replace("\n… omitted …\n", "");
  expect(result).toContain((Buffer.byteLength(large)-Buffer.byteLength(retained)) + " bytes elided");
});

test("large media cannot escape into event details or model history", async () => {
  let next = "";
  const url = "data:image/png;base64," + "a".repeat(100000);
  const harness = createHarness({async *stream({messages}) {
    if (!messages.length) yield {type:"tool_calls", toolCalls:[{function:{name:"fixture", arguments:"{}"}}]};
    else next = JSON.stringify(messages.at(-1));
  }});
  const tool: Tool = {definition:{type:"function",function:{name:"fixture"}}, execute:async () => ({
    content:"[Attachment saved: image]", details:[{base64Url:url}],
    parts:[{type:"image_url", image_url:{url}}]
  })};
  for await (const event of harness.run([], [tool])) {
    if (event.type === "tool_result") {
      expect(JSON.stringify(event.result).length).toBeLessThan(16384);
      expect(event.result.content).toContain("omitted");
      expect(event.result.content).not.toContain("Attachment saved");
    }
  }
  expect(next).toContain("omitted");
  expect(next.length).toBeLessThan(16384);
});

test("many small audio parts or persisted extras cannot evade the aggregate cap", async () => {
  const part = {type:"input_audio" as const, input_audio:{data:"a".repeat(2048),format:"wav" as const}};
  const audio = await boundResult({content:"audio", parts:Array(10).fill(part)});
  expect(audio.parts).toBeUndefined();
  const extras = await boundResult({content:"extras",details:[{base64Url:"a".repeat(20000)}]});
  expect(extras.details).toEqual([]);
});

test("multibyte line clipping counts bytes even with no head-tail cut", async () => {
  const result = await boundOutput("😀".repeat(250000), null);
  expect(result).toContain("992000 bytes elided");
});
