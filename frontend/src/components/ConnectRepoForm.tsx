"use client";

import { useState } from "react";
import { GitBranch, Loader2, Plus } from "lucide-react";

interface ConnectRepoFormProps {
  onConnect: (url: string) => Promise<void>;
}

const EXAMPLE_REPOS = [
  "https://github.com/kelseyhightower/nocode",
  "https://github.com/pallets/click",
];

export function ConnectRepoForm({ onConnect }: ConnectRepoFormProps) {
  const [url, setUrl] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = url.trim();
    if (!trimmed) {
      setError("Enter a public GitHub HTTPS URL.");
      return;
    }

    setError(null);
    setSubmitting(true);
    try {
      await onConnect(trimmed);
      setUrl("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to connect repository.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-2.5 border-b border-slate-800/80 p-4">
      <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
        <GitBranch className="h-3.5 w-3.5 text-indigo-400" />
        <span>Connect Repository</span>
      </div>

      <div className="flex gap-2">
        <input
          type="url"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          placeholder="https://github.com/owner/repo"
          aria-label="GitHub repository HTTPS URL"
          className="min-w-0 flex-1 rounded-lg border border-slate-700/80 bg-slate-900/90 px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
          disabled={submitting}
        />
        <button
          type="submit"
          disabled={submitting}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-2 text-xs font-medium text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {submitting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />}
          <span>Index</span>
        </button>
      </div>

      {error && (
        <p className="rounded-md border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-xs text-rose-300">
          {error}
        </p>
      )}

      <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-slate-500">
        <span>Try:</span>
        {EXAMPLE_REPOS.map((sample) => (
          <button
            key={sample}
            type="button"
            onClick={() => setUrl(sample)}
            className="rounded border border-slate-800 bg-slate-900/60 px-1.5 py-0.5 font-mono text-[10px] text-slate-400 hover:border-slate-700 hover:text-slate-200"
          >
            {sample.replace("https://github.com/", "")}
          </button>
        ))}
      </div>
    </form>
  );
}
