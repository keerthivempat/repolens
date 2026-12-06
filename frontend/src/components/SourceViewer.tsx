"use client";

import { Code2, Copy, Check, FileCode2 } from "lucide-react";
import { useState } from "react";
import type { SourceReference } from "@/lib/types";

interface SourceViewerProps {
  sources: SourceReference[];
  activeSourceId: string | null;
  onSelectSource: (chunkId: string) => void;
}

export function SourceViewer({ sources, activeSourceId, onSelectSource }: SourceViewerProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const activeSource =
    sources.find((s) => s.chunk_id === activeSourceId) ?? (sources.length > 0 ? sources[0] : null);

  async function handleCopy(source: SourceReference) {
    try {
      await navigator.clipboard.writeText(source.content);
      setCopiedId(source.chunk_id);
      setTimeout(() => setCopiedId(null), 1500);
    } catch {
      // Ignore clipboard permission errors in headless environments
    }
  }

  return (
    <aside className="flex h-full flex-col border-l border-slate-800/80 bg-[#0b101b]">
      <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-3">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
          <Code2 className="h-4 w-4 text-indigo-400" />
          <span>Source References</span>
        </div>
        <span className="rounded bg-slate-800/80 px-2 py-0.5 font-mono text-[11px] text-slate-300">
          {sources.length} matched
        </span>
      </div>

      {sources.length === 0 ? (
        <div className="flex flex-1 flex-col items-center justify-center p-6 text-center text-slate-500">
          <FileCode2 className="mb-2 h-8 w-8 text-slate-700" />
          <p className="text-xs font-medium text-slate-400">No source snippets yet</p>
          <p className="mt-1 max-w-xs text-[11px] text-slate-500">
            Ask a question about an indexed repository to inspect the exact retrieved files, line
            numbers, and similarity scores.
          </p>
        </div>
      ) : (
        <div className="flex flex-1 flex-col overflow-hidden">
          {/* Source Selector Tabs */}
          <div className="max-h-48 space-y-1.5 overflow-y-auto border-b border-slate-800/80 p-3">
            {sources.map((src, idx) => {
              const selected = activeSource?.chunk_id === src.chunk_id;
              return (
                <button
                  key={src.chunk_id}
                  type="button"
                  onClick={() => onSelectSource(src.chunk_id)}
                  className={`flex w-full items-center justify-between gap-2 rounded-lg border px-2.5 py-2 text-left transition ${
                    selected
                      ? "border-indigo-500/60 bg-indigo-950/40 text-slate-100"
                      : "border-slate-800 bg-slate-900/40 text-slate-300 hover:border-slate-700"
                  }`}
                >
                  <div className="min-w-0">
                    <div className="truncate font-mono text-[11px] font-medium">
                      [{idx + 1}] {src.file_path}
                    </div>
                    <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[10px] text-slate-400">
                      <span>
                        Lines {src.start_line}–{src.end_line} · {src.language}
                      </span>
                      {src.match_type && (
                        <span className="rounded bg-slate-800 px-1 py-0.2 text-[9px] uppercase text-indigo-300">
                          {src.match_type}
                        </span>
                      )}
                    </div>
                  </div>
                  <span className="shrink-0 rounded bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                    {(src.similarity * 100).toFixed(1)}%
                  </span>
                </button>
              );
            })}
          </div>

          {/* Code Snippet with Exact Line Numbers */}
          {activeSource && (
            <div className="flex flex-1 flex-col overflow-hidden">
              <div className="flex items-center justify-between border-b border-slate-800/80 bg-slate-900/60 px-3 py-2">
                <div className="min-w-0 truncate font-mono text-[11px] text-indigo-300">
                  {activeSource.file_path}:L{activeSource.start_line}-L{activeSource.end_line}
                </div>
                <button
                  type="button"
                  onClick={() => void handleCopy(activeSource)}
                  className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800/70 px-2 py-1 text-[10px] text-slate-300 hover:bg-slate-700"
                >
                  {copiedId === activeSource.chunk_id ? (
                    <>
                      <Check className="h-3 w-3 text-emerald-400" />
                      <span>Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" />
                      <span>Copy</span>
                    </>
                  )}
                </button>
              </div>

              <div className="flex-1 overflow-auto bg-[#070b13] p-3 font-mono text-xs leading-relaxed">
                {activeSource.content.split("\n").map((line, offset) => {
                  const lineNumber = activeSource.start_line + offset;
                  return (
                    <div key={lineNumber} className="flex hover:bg-slate-800/40">
                      <span className="mr-4 w-10 shrink-0 select-none text-right text-slate-600">
                        {lineNumber}
                      </span>
                      <pre className="whitespace-pre text-slate-200">{line || " "}</pre>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </aside>
  );
}
