/* Adapted from https://github.com/mudler/nib/blob/v0.16.1/mcp/compress.go
MIT License

Copyright (c) 2023-2025 Ettore Di Giacinto (mudler@localai.io)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
import type { ToolResult } from "./types.js";

const utf8 = new TextEncoder();
const budget = 16 * 1024;
const head = 4096;

const lifetime = 24 * 60 * 60 * 1000;
const namePattern = /^nyx-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\.txt$/;
const prefix = "nyx-output://";
const legacy = "browser OPFS /nyx-output/";
const advice = "Narrow the original command with grep, head or tail. For files use read_file with start_line and end_line (1-based).";

async function directory() {
  return (await navigator.storage.getDirectory()).getDirectoryHandle("nyx-output", { create: true });
}

// Sweep only generated names. A stale or inaccessible entry must not block another spill.
async function sweep(dir: FileSystemDirectoryHandle) {
  for await (const name of dir.keys()) {
    if (!namePattern.test(name)) continue;
    try {
      const file = await (await dir.getFileHandle(name)).getFile();
      if (Date.now() - file.lastModified >= lifetime) await dir.removeEntry(name);
    } catch { /* another tab may have removed it */ }
  }
}

export function outputReference(text?: string): string | undefined {
  const line = text?.split("\n").reverse().find(line => line.startsWith("Full cleaned output saved in "));
  const ref = line?.slice("Full cleaned output saved in ".length);
  if (!ref) return;
  const name = ref.startsWith(legacy) ? ref.slice(legacy.length) : ref.startsWith(prefix) ? ref.slice(prefix.length) : "";
  if (namePattern.test(name)) return prefix + name;
}

export async function outputFile(ref: string) {
  const name = ref.slice(prefix.length);
  if (!ref.startsWith(prefix) || !namePattern.test(name)) throw Error("Invalid NYX output reference");
  const dir = await directory();
  const file = await (await dir.getFileHandle(name)).getFile();
  if (Date.now() - file.lastModified >= lifetime) {
    await dir.removeEntry(name);
    throw Error("NYX output expired");
  }
  return file;
}

// Called by the app only after normal read_file permission checks.
// Offsets count Unicode code points within the selected line range.
export async function readOutputPage(args: Record<string, unknown>): Promise<string | undefined> {
  if (typeof args.path !== "string") return;
  const path = args.path.startsWith(legacy) ? prefix + args.path.slice(legacy.length) : args.path;
  if (!path.startsWith(prefix)) return;
  const [query, offsetText = "0", extra] = path.split("#offset=");
  const [ref, search, invalid] = query.split("#grep=");
  if (invalid !== undefined || (search !== undefined && (!search || search.length > 512 || /[\s#]/.test(search)))) {
    throw Error("Use #grep= followed by a URL-encoded literal (max 512 characters)");
  }
  const needle = search && decodeURIComponent(search);
  const offset = Number(offsetText);
  const start = Number(args.start_line ?? 1);
  const end = Number(args.end_line ?? Number.MAX_SAFE_INTEGER);
  if (extra !== undefined || !/^\d+$/.test(offsetText) || ![offset, start, end].every(Number.isSafeInteger)
      || start < 1 || end < start) throw Error("Invalid NYX output range");
  const file = await outputFile(ref);
  const lines = (await file.text()).split("\n").slice(start - 1, end);
  const selected = lines.flatMap((line, i) => {
    if (needle && !line.includes(needle)) return [];
    return [args.append_loc === true ? (start + i) + "→" + line : line];
  }).join("\n");

  // Keep legacy code-point offsets. Reserve the continuation inside the byte cap.
  let skip = 0;
  for (let n = 0; n < offset && skip < selected.length; n++) {
    skip += selected.codePointAt(skip)! > 0xffff ? 2 : 1;
  }
  const remaining = selected.slice(skip);
  const bytes = utf8.encode(remaining.slice(0, budget + 1));
  if (bytes.length <= budget) return remaining;
  const next = (n: number) => "\n[Next read_file path: " + query + "#offset=" + n + " (keep range and append_loc)]";
  let cut = budget - utf8.encode(next(offset + budget)).length;
  while ((bytes[cut] & 192) === 128) cut--;
  const page = new TextDecoder("utf-8", {ignoreBOM:true}).decode(bytes.subarray(0, cut));
  return page + next(offset + Array.from(page).length);
}

// A page was already bounded by the reader. Preserve long lines and repeats
// without trusting a path or a model-supplied flag to disable output limits.
const pages = new WeakSet<object>();
export async function readOutputResult(args: Record<string, unknown>) {
  const content = await readOutputPage(args);
  if (content === undefined) return;
  const result = { content, isError: false };
  pages.add(result);
  return result;
}
export function isOutputPage(result: object) {
  return pages.has(result);
}

async function save(text: string): Promise<string> {
  const name = "nyx-" + crypto.randomUUID() + ".txt";
  if (typeof window === "undefined" && typeof process !== "undefined" && process.versions?.node) {
    const fs = await import("node:fs/promises");
    const path = await import("node:path");
    const os = await import("node:os");
    const dir = os.tmpdir();
    for (const entry of await fs.readdir(dir)) {
      if (!namePattern.test(entry)) continue;
      const stale = path.join(dir, entry);
      try {
        const stat = await fs.lstat(stale);
        if (stat.isFile() && Date.now() - stat.mtimeMs >= lifetime) await fs.unlink(stale);
      } catch { /* another process may have removed it */ }
    }
    const file = path.join(dir, name);
    await fs.writeFile(file, text, { flag: "wx", mode: 0o600 });
    return file;
  }
  const dir = await directory();
  await sweep(dir);
  const file = await dir.getFileHandle(name, { create: true });
  const writer = await file.createWritable();
  try {
    await writer.write(text);
    await writer.close();
  } catch (error) {
    await dir.removeEntry(name).catch(() => {});
    throw error;
  }
  return prefix + name;
}

function compact(text: string) {
  // Track synthetic markers so the count reflects source bytes actually lost.
  let position = 0;
  const markers: [number, number][] = [];
  function marker(value: string) {
    const start = position;
    position += utf8.encode(value).length;
    markers.push([start, position]);
  }
  const lines = text.split("\n");
  const out: string[] = [];
  for (let i = 0; i < lines.length;) {
    const line = lines[i++];
    let duplicates = 0;
    while (i < lines.length && lines[i] === line) {
      duplicates++;
      i++;
    }
    let end = 0;
    for (let n = 0; n < 2000 && end < line.length; n++) {
      end += line.codePointAt(end)! > 0xffff ? 2 : 1;
    }
    const prefix = line.slice(0, end);
    const short = end < line.length ? prefix + " …" : prefix;
    const record = () => {
      if (out.length) position++;
      position += utf8.encode(prefix).length;
      if (short !== prefix) marker(" …");
    };
    record();
    out.push(short);
    if (duplicates === 1) { record(); out.push(short); }
    if (duplicates >= 2) {
      const label = "  [" + duplicates + " repeated lines]";
      marker("\n" + label);
      out.push(label);
    }
  }
  return { body: out.join("\n"), markers };
}

export async function boundOutput(raw: string, spill: typeof save | null = save): Promise<string> {
  return limitText(raw, spill, budget);
}

async function limitText(raw: string, spill: typeof save | null, limit: number): Promise<string> {
  const clean = raw.replace(/\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[()][AB012]|[=>78])/g, "");
  const size = utf8.encode(clean).length;
  let notice = "";
  if (spill && size >= 65536) {
    try {
      const location = await spill(clean);
      notice = "\nFull cleaned output saved in " + location +
        "\nUse read_file on this path within 24 hours." +
        (location.startsWith(prefix) ? " Append #grep=URL_ENCODED_LITERAL to filter lines, or #offset=N to jump by characters. Follow page links." : " Set start_line and end_line to page.");
    } catch {
      notice = "\nCould not save full output. " + advice;
    }
  }
  const {body, markers} = compact(clean);
  const bytes = utf8.encode(body);
  const markerBytes = markers.reduce((n, [a,b]) => n + b - a, 0);
  const compactLoss = size - bytes.length + markerBytes;
  const summary = compactLoss ? "\n[" + compactLoss + " bytes elided during compaction]" : "";
  if (bytes.length + utf8.encode(summary + notice).length <= limit) return body + summary + notice;

  const warning = (lost: number) => "[Output truncated from " + size + " bytes; " + lost + " bytes elided. " + advice + "]\n";
  const gap = "\n… omitted …\n";
  if (utf8.encode(notice).length > 1024) notice = "\nArtifact path too long to display.";
  const tail = limit - head - utf8.encode(warning(size) + gap + notice).length;
  let left = head;
  let right = bytes.length - tail;
  while ((bytes[left] & 192) === 128) left--;
  while ((bytes[right] & 192) === 128) right++;
  let lost = size - left - (bytes.length - right);
  for (const [a,b] of markers) {
    lost += Math.max(0, Math.min(left,b) - a) + Math.max(0, b - Math.max(right,a));
  }
  const decode = new TextDecoder("utf-8", { ignoreBOM: true });
  return warning(lost) + decode.decode(bytes.subarray(0, left)) + gap + decode.decode(bytes.subarray(right)) + notice;
}

// Charge both model parts and persisted attachment arrays. Keep media intact
// or omit it as a batch so the two views never disagree about which survived.
function mediaSize(value: unknown) {
  if (!Array.isArray(value) || !value.length) return 0;
  let size = 1;
  for (const item of value) {
    size += utf8.encode(JSON.stringify(item)).length + 1;
    if (size > budget) break;
  }
  return size;
}

export function exceedsMediaBudget(details: unknown) {
  return mediaSize(details) > budget / 2;
}

export async function boundResult(result: ToolResult): Promise<ToolResult> {
  const media = mediaSize(result.parts) + mediaSize(result.details);
  if (!media && isOutputPage(result) && utf8.encode(result.content).length <= budget) return result;
  if (media > budget / 2) {
    const raw = result.content.replace(/\[Attachment saved: [^\n]*?\]/g, "[Attachment omitted]");
    const warning = "[Media omitted: attachments exceed the 8192-byte combined allowance.]\n";
    return { ...result, parts: undefined, details: Array.isArray(result.details) ? [] : result.details,
      content: warning + await limitText(raw, save, budget - utf8.encode(warning).length) };
  }
  return { ...result, content: await limitText(result.content, save, budget - media) };
}
