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

async function save(text: string): Promise<string> {
  const name = "nyx-" + crypto.randomUUID() + ".txt";
  if (typeof window === "undefined" && typeof process !== "undefined" && process.versions?.node) {
    const fs = await import("node:fs/promises");
    const path = await import("node:path");
    const os = await import("node:os");
    const file = path.join(os.tmpdir(), name);
    await fs.writeFile(file, text, { flag: "wx", mode: 0o600 });
    return file;
  }
  const root = await navigator.storage.getDirectory();
  const dir = await root.getDirectoryHandle("nyx-output", { create: true });
  const file = await dir.getFileHandle(name, { create: true });
  const writer = await file.createWritable();
  try {
    await writer.write(text);
    await writer.close();
  } catch (error) {
    await dir.removeEntry(name).catch(() => {});
    throw error;
  }
  return "browser OPFS /nyx-output/" + name;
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

export async function boundOutput(raw: string, spill = save): Promise<string> {
  const clean = raw.replace(/\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[()][AB012]|[=>78])/g, "");
  const size = utf8.encode(clean).length;
  let notice = "";
  if (size >= 65536) {
    try {
      const location = await spill(clean);
      notice = "\nFull cleaned output saved in " + location;
    } catch {
      notice = "\nCould not save full output. Retry with a narrower query.";
    }
  }
  const body = compact(clean);
  const bytes = utf8.encode(body);
  if (bytes.length + utf8.encode(notice).length <= budget) return body + notice;

  const warning = "[Output truncated from " + size + " bytes. Narrow the query or request specific lines.]\n";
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
