"use client";

import { useState } from "react";
import { Bot, Loader2, Send, Sparkles, User } from "lucide-react";
import type { ChatMessage, Repository, SourceReference } from "@/lib/types";

interface ChatPanelProps {
  repository: Repository | null;
  messages: ChatMessage[];
  loading: boolean;
  onAsk: (question: string, topK: number) => Promise<void>;
  onSelectSource: (source: SourceReference) => void;
}

const SUGGESTED_QUESTIONS = [
  "What is the overall architecture and entry point of this repository?",
  "How are configuration and environment variables handled?",
  "Where are the main API routes or core functions defined?",
];

export function ChatPanel({
  repository,
  messages,
  loading,
  onAsk,
  onSelectSource,
}: ChatPanelProps) {
  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(6);

  const isReady = repository?.status === "ready";

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || !isReady || loading) return;
    setQuestion("");
    await onAsk(trimmed, topK);
  }

  if (!repository) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-8 max-w-md">
          <Sparkles className="mx-auto mb-3 h-8 w-8 text-indigo-400" />
          <h2 className="text-base font-semibold text-slate-100">Select or Connect a Repository</h2>
          <p className="mt-2 text-xs leading-relaxed text-slate-400">
            RepoLens safely shallow-clones public GitHub repositories, excludes binaries and secrets,
            indexes code chunks with <code className="text-indigo-300">pgvector</code>, and answers
            questions grounded in exact file paths and line numbers.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-1 flex-col overflow-hidden">
      {/* Selected Repository Header */}
      <div className="flex items-center justify-between border-b border-slate-800/80 bg-slate-900/40 px-5 py-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h2 className="truncate text-sm font-semibold text-slate-100">
              {repository.owner}/{repository.name}
            </h2>
            <a
              href={repository.url}
              target="_blank"
              rel="noreferrer"
              className="text-[11px] text-indigo-400 hover:underline"
            >
              GitHub ↗
            </a>
          </div>
          <p className="mt-0.5 text-[11px] text-slate-400">
            Status: <span className="font-medium text-slate-200">{repository.status}</span> ·{" "}
            {repository.file_count} files · {repository.chunk_count} indexed chunks
          </p>
        </div>

        <label className="flex items-center gap-2 text-[11px] text-slate-400">
          <span>Top-K</span>
          <select
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200 focus:border-indigo-500 focus:outline-none"
          >
            {[3, 6, 10, 15].map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </select>
        </label>
      </div>

      {/* Chat Messages */}
      <div className="flex-1 space-y-4 overflow-y-auto p-5">
        {!isReady && (
          <div className="space-y-2 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-amber-200">
            <div>
              {repository.status === "failed"
                ? `Indexing failed: ${repository.error_message || "Unknown error"}`
                : `Repository is currently ${repository.status}... Questions will unlock automatically once indexing finishes.`}
            </div>
            {repository.total_chunks > 0 && (
              <div className="space-y-1 pt-1">
                <div className="flex items-center justify-between text-[11px] text-amber-100/90">
                  <span>
                    Staged {repository.embedded_chunks} / {repository.total_chunks} chunks
                  </span>
                  <span>
                    {Math.min(
                      100,
                      Math.round((repository.embedded_chunks / repository.total_chunks) * 100)
                    )}
                    %
                    {repository.retry_count > 0 ? ` · ${repository.retry_count} retries` : ""}
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-amber-950/60">
                  <div
                    className="h-full rounded-full bg-amber-400 transition-all duration-300"
                    style={{
                      width: `${Math.min(
                        100,
                        Math.round((repository.embedded_chunks / repository.total_chunks) * 100)
                      )}%`,
                    }}
                  />
                </div>
              </div>
            )}
            {repository.progress_message && (
              <div className="text-[11px] text-amber-100/80">{repository.progress_message}</div>
            )}
          </div>
        )}

        {messages.length === 0 && isReady && (
          <div className="space-y-3 rounded-xl border border-slate-800/80 bg-slate-900/40 p-5">
            <p className="text-xs font-medium text-slate-300">
              Ask a question about <span className="text-indigo-300">{repository.owner}/{repository.name}</span>:
            </p>
            <div className="flex flex-wrap gap-2">
              {SUGGESTED_QUESTIONS.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => void onAsk(q, topK)}
                  className="rounded-lg border border-slate-700/80 bg-slate-900/80 px-3 py-1.5 text-left text-xs text-slate-300 transition hover:border-indigo-500/50 hover:text-white"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`flex gap-3 ${msg.role === "user" ? "justify-end" : "justify-start"}`}
          >
            {msg.role === "assistant" && (
              <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-indigo-500/20 text-indigo-300">
                <Bot className="h-4 w-4" />
              </div>
            )}

            <div
              className={`max-w-2xl rounded-xl px-4 py-3 text-xs leading-relaxed ${
                msg.role === "user"
                  ? "bg-indigo-600 text-white"
                  : msg.error
                    ? "border border-rose-500/40 bg-rose-950/40 text-rose-200"
                    : "border border-slate-800 bg-slate-900/80 text-slate-200"
              }`}
            >
              <div className="whitespace-pre-wrap">{msg.text}</div>

              {msg.coverage && (
                <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-[10px] text-slate-400">
                  <span
                    className={`rounded border px-1.5 py-0.5 font-medium ${
                      msg.coverage.assessment === "no_evidence_in_inspected_files"
                        ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
                        : msg.coverage.assessment === "insufficient_coverage"
                          ? "border-rose-500/30 bg-rose-500/10 text-rose-300"
                          : "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                    }`}
                  >
                    {msg.coverage.assessment === "no_evidence_in_inspected_files"
                      ? "No evidence in inspected files"
                      : msg.coverage.assessment === "insufficient_coverage"
                        ? "Insufficient repository coverage"
                        : "Evidence candidates found"}
                  </span>
                  <span>
                    {msg.coverage.indexed_files}/{msg.coverage.repository_files} files ·{" "}
                    {msg.coverage.indexed_chunks} chunks
                  </span>
                  {msg.coverage.keyword_search_executed && (
                    <span>· {msg.coverage.keyword_matched_chunks} keyword hits</span>
                  )}
                </div>
              )}

              {msg.sources && msg.sources.length > 0 && (
                <div className="mt-3 border-t border-slate-800 pt-2.5">
                  <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                    Citations (click to inspect)
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {msg.sources.map((src) => (
                      <button
                        key={src.chunk_id}
                        type="button"
                        onClick={() => onSelectSource(src)}
                        className="rounded border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 font-mono text-[10px] text-indigo-300 hover:bg-indigo-500/20"
                      >
                        {src.file_path}:L{src.start_line}-L{src.end_line}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {msg.meta && (
                <div className="mt-2 text-[10px] text-slate-500">
                  embed: {msg.meta.embedding_provider} · llm: {msg.meta.llm_provider} ({msg.meta.model})
                </div>
              )}
            </div>

            {msg.role === "user" && (
              <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-slate-800 text-slate-300">
                <User className="h-4 w-4" />
              </div>
            )}
          </div>
        ))}

        {loading && (
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
            <span>Searching pgvector index & generating grounded answer...</span>
          </div>
        )}
      </div>

      {/* Question Input */}
      <form onSubmit={handleSubmit} className="border-t border-slate-800/80 bg-slate-900/50 p-4">
        <div className="flex gap-2">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            disabled={!isReady || loading}
            placeholder={
              isReady
                ? "Ask how a feature works, where logic lives, or trace a symbol..."
                : "Waiting for repository indexing to finish..."
            }
            className="min-w-0 flex-1 rounded-xl border border-slate-700/80 bg-slate-950/90 px-4 py-2.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 disabled:opacity-50"
          />
          <button
            type="submit"
            disabled={!isReady || loading || !question.trim()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2.5 text-xs font-medium text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Send className="h-3.5 w-3.5" />
            <span>Ask</span>
          </button>
        </div>
      </form>
    </div>
  );
}
