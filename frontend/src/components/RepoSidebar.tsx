"use client";

import { AlertCircle, CheckCircle2, FolderGit2, Loader2, RefreshCw, Trash2 } from "lucide-react";
import type { Repository, RepositoryStatus } from "@/lib/types";

interface RepoSidebarProps {
  repositories: Repository[];
  selectedRepoId: string | null;
  onSelect: (repoId: string) => void;
  onReindex: (url: string) => Promise<void>;
  onDelete: (repoId: string) => Promise<void>;
}

const STATUS_BADGE: Record<RepositoryStatus, { label: string; className: string }> = {
  pending: { label: "Pending", className: "border-amber-500/30 bg-amber-500/10 text-amber-300" },
  cloning: { label: "Cloning", className: "border-sky-500/30 bg-sky-500/10 text-sky-300" },
  indexing: { label: "Indexing", className: "border-indigo-500/30 bg-indigo-500/10 text-indigo-300" },
  ready: { label: "Ready", className: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300" },
  failed: { label: "Failed", className: "border-rose-500/30 bg-rose-500/10 text-rose-300" },
};

export function RepoSidebar({
  repositories,
  selectedRepoId,
  onSelect,
  onReindex,
  onDelete,
}: RepoSidebarProps) {
  if (repositories.length === 0) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center p-6 text-center text-slate-500">
        <FolderGit2 className="mb-2 h-8 w-8 text-slate-600" />
        <p className="text-xs font-medium text-slate-400">No repositories indexed yet</p>
        <p className="mt-1 text-[11px] text-slate-500">
          Paste any public GitHub HTTPS URL above to clone, chunk, and embed its codebase.
        </p>
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-y-auto p-3 space-y-2">
      {repositories.map((repo) => {
        const isSelected = repo.id === selectedRepoId;
        const badge = STATUS_BADGE[repo.status] ?? STATUS_BADGE.pending;
        const isBusy = repo.status === "pending" || repo.status === "cloning" || repo.status === "indexing";

        return (
          <div
            key={repo.id}
            onClick={() => onSelect(repo.id)}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") onSelect(repo.id);
            }}
            className={`group rounded-xl border p-3 transition cursor-pointer ${
              isSelected
                ? "border-indigo-500/60 bg-indigo-950/30 shadow-sm"
                : "border-slate-800/80 bg-slate-900/40 hover:border-slate-700 hover:bg-slate-900/80"
            }`}
          >
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <div className="truncate text-xs font-semibold text-slate-100">
                  {repo.owner}/{repo.name}
                </div>
                <div className="mt-0.5 truncate font-mono text-[10px] text-slate-500">
                  {repo.default_branch ? `${repo.default_branch}` : "default"}
                  {repo.commit_sha ? ` · ${repo.commit_sha.slice(0, 7)}` : ""}
                </div>
              </div>

              <span
                className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium ${badge.className}`}
              >
                {isBusy && <Loader2 className="h-2.5 w-2.5 animate-spin" />}
                {repo.status === "ready" && <CheckCircle2 className="h-2.5 w-2.5" />}
                {repo.status === "failed" && <AlertCircle className="h-2.5 w-2.5" />}
                {badge.label}
              </span>
            </div>

            {repo.status === "failed" && repo.error_message && (
              <p className="mt-2 line-clamp-2 rounded bg-rose-950/40 px-2 py-1 text-[11px] text-rose-300">
                {repo.error_message}
              </p>
            )}

            {(isBusy || (repo.status === "failed" && repo.embedded_chunks > 0)) && (
              <div className="mt-2 space-y-1">
                {repo.total_chunks > 0 && (
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[10px] text-slate-400">
                      <span>
                        {repo.embedded_chunks}/{repo.total_chunks} chunks
                      </span>
                      <span>
                        {Math.min(100, Math.round((repo.embedded_chunks / repo.total_chunks) * 100))}%
                        {repo.retry_count > 0 ? ` · ${repo.retry_count} retries` : ""}
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-indigo-500 transition-all duration-300"
                        style={{
                          width: `${Math.min(
                            100,
                            Math.round((repo.embedded_chunks / repo.total_chunks) * 100)
                          )}%`,
                        }}
                      />
                    </div>
                  </div>
                )}
                {repo.progress_message && (
                  <p className="line-clamp-2 text-[10px] text-indigo-300/90">
                    {repo.progress_message}
                  </p>
                )}
              </div>
            )}

            <div className="mt-2.5 flex items-center justify-between text-[11px] text-slate-400">
              <span>
                {repo.file_count} files · {repo.chunk_count} chunks
                {repo.status === "ready" && repo.retry_count > 0
                  ? ` · ${repo.retry_count} retries`
                  : ""}
              </span>
              <div className="flex items-center gap-1 opacity-80 group-hover:opacity-100">
                <button
                  type="button"
                  title="Re-index repository"
                  disabled={isBusy}
                  onClick={(e) => {
                    e.stopPropagation();
                    void onReindex(repo.url);
                  }}
                  className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100 disabled:opacity-40"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  title="Delete repository"
                  onClick={(e) => {
                    e.stopPropagation();
                    void onDelete(repo.id);
                  }}
                  className="rounded p-1 text-slate-400 hover:bg-rose-500/20 hover:text-rose-300"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}
