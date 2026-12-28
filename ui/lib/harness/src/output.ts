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
  const [ref, offsetText = "0", extra] = path.split("#offset=");
  const offset = Number(offsetText);
  const start = Number(args.start_line ?? 1);
  const end = Number(args.end_line ?? Number.MAX_SAFE_INTEGER);
  if (extra !== undefined || !/^\d+$/.test(offsetText) || ![offset, start, end].every(Number.isSafeInteger)
      || start < 1 || end < start) throw Error("Invalid NYX output range");
  const file = await outputFile(ref);
  const lines = (await file.text()).split("\n").slice(start - 1, end);
  const selected = args.append_loc === true ? lines.map((line, i) => (start + i) + "→" + line).join("\n") : lines.join("\n");
  let index = 0;
  let page = "";
  for (const char of selected) {
    if (index++ < offset) continue;
    if (index > offset + 1800) {
      return page + "\n[Next read_file path: " + ref + "#offset=" + (offset + 1800) + " (keep the same line range)]";
    }
    page += char;
  }
  return page;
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

function compact(text: string): string {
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
    const short = end < line.length ? line.slice(0, end) + " …" : line;
    out.push(short);
    if (duplicates === 1) out.push(short);
    if (duplicates >= 2) out.push("  [" + duplicates + " repeated lines]");
  }
  return out.join("\n");
}

export async function boundOutput(raw: string, spill: typeof save | null = save): Promise<string> {
  const clean = raw.replace(/\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[()][AB012]|[=>78])/g, "");
  const size = utf8.encode(clean).length;
  let notice = "";
  if (spill && size >= 65536) {
    try {
      const location = await spill(clean);
      notice = "\nFull cleaned output saved in " + location +
        "\nUse read_file on this path within 24 hours." +
        (location.startsWith(prefix) ? " Follow #offset= links for subsequent pages." : " Set start_line and end_line to page.");
    } catch {
      notice = "\nCould not save full output. " + advice;
    }
  }
  const body = compact(clean);
  const bytes = utf8.encode(body);
  if (bytes.length + utf8.encode(notice).length <= budget) return body + notice;

  const warning = "[Output truncated from " + size + " bytes. " + advice + "]\n";
  const gap = "\n… omitted …\n";
  if (utf8.encode(notice).length > 1024) notice = "\nArtifact path too long to display.";
  const tail = budget - head - utf8.encode(warning + gap + notice).length;
  let left = head;
  let right = bytes.length - tail;
  while ((bytes[left] & 192) === 128) left--;
  while ((bytes[right] & 192) === 128) right++;
  const decode = new TextDecoder("utf-8", { ignoreBOM: true });
  return warning + decode.decode(bytes.subarray(0, left)) + gap + decode.decode(bytes.subarray(right)) + notice;
}
