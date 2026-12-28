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

// This is a delivery status. The command may already have changed state.
function rejection(bytes: number, exitCode?: number, upstream = false) {
  return JSON.stringify({
    status: "OUTPUT_LIMIT_EXCEEDED",
    output_limit_bytes: budget,
    media_limit_bytes: budget / 2,
    observed_bytes_at_least: bytes,
    output_delivered: false,
    upstream_truncated: upstream,
    exit_code: exitCode,
    guidance: "Narrow the requested output. Check existing effects before repeating a command.",
  });
}

function cleanText(raw: string) {
  const clean = raw.replace(/\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[()][AB012]|[=>78])/g, "");
  return clean;
}

export function boundOutput(raw: string): string {
  const clean = cleanText(raw);
  const bytes = utf8.encode(clean).length;
  return bytes > budget ? rejection(bytes) : clean;
}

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

export function boundResult(result: ToolResult, toolName?: string): ToolResult {
  const content = cleanText(result.content);
  const media = mediaSize(result.parts) + mediaSize(result.details);
  const bytes = utf8.encode(content).length + media;
  // The server can cut a file at a line boundary below the harness limit.
  const shell = toolName === "exec_shell_command";
  const exit = shell && /\n\[exit code: (-?\d+)\](?: \[exit due to timed out\])?$/.exec(content);
  const upstream = (toolName === "read_file" && content.endsWith("[output truncated]")) ||
    (shell && content.includes("[output truncated]\n[exit code:"));
  const observed = shell ? Math.max(bytes, utf8.encode(result.content).length + media) : bytes;
  if (upstream || media > budget / 2 || observed > budget) {
    return { content: rejection(observed, exit ? Number(exit[1]) : undefined, upstream), isError: result.isError, durationMs: result.durationMs };
  }
  return { ...result, content };
}
