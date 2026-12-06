"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { Database, ScanSearch } from "lucide-react";
import { ChatPanel } from "@/components/ChatPanel";
import { ConnectRepoForm } from "@/components/ConnectRepoForm";
import { RepoSidebar } from "@/components/RepoSidebar";
import { SourceViewer } from "@/components/SourceViewer";
import {
  connectRepository,
  deleteRepository,
  fetchHealth,
  listRepositories,
  queryRepository,
} from "@/lib/api";
import type { ChatMessage, HealthStatus, Repository, SourceReference } from "@/lib/types";

export default function HomePage() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [repositories, setRepositories] = useState<Repository[]>([]);
  const [selectedRepoId, setSelectedRepoId] = useState<string | null>(null);
  const [chatsByRepo, setChatsByRepo] = useState<Record<string, ChatMessage[]>>({});
  const [sourcesByRepo, setSourcesByRepo] = useState<Record<string, SourceReference[]>>({});
  const [activeSourceId, setActiveSourceId] = useState<string | null>(null);
  const [queryLoading, setQueryLoading] = useState(false);

  const refreshData = useCallback(async () => {
    try {
      const [repos, healthRes] = await Promise.all([listRepositories(), fetchHealth()]);
      setRepositories(repos);
      setHealth(healthRes);
      setSelectedRepoId((current) => {
        if (current && repos.some((r) => r.id === current)) return current;
        return repos[0]?.id ?? null;
      });
    } catch {
      // Backend may be starting up
    }
  }, []);

  useEffect(() => {
    void refreshData();
  }, [refreshData]);

  // Poll every 2s while any repository is actively indexing
  const hasActiveJobs = useMemo(
    () => repositories.some((r) => ["pending", "cloning", "indexing"].includes(r.status)),
    [repositories]
  );

  useEffect(() => {
    if (!hasActiveJobs) return;
    const timer = setInterval(() => {
      void refreshData();
    }, 2000);
    return () => clearInterval(timer);
  }, [hasActiveJobs, refreshData]);

  const selectedRepo = useMemo(
    () => repositories.find((r) => r.id === selectedRepoId) ?? null,
    [repositories, selectedRepoId]
  );

  const currentMessages = selectedRepoId ? chatsByRepo[selectedRepoId] ?? [] : [];
  const currentSources = selectedRepoId ? sourcesByRepo[selectedRepoId] ?? [] : [];

  async function handleConnect(url: string) {
    const repo = await connectRepository(url);
    setSelectedRepoId(repo.id);
    await refreshData();
  }

  async function handleDelete(repoId: string) {
    await deleteRepository(repoId);
    setChatsByRepo((prev) => {
      const next = { ...prev };
      delete next[repoId];
      return next;
    });
    setSourcesByRepo((prev) => {
      const next = { ...prev };
      delete next[repoId];
      return next;
    });
    if (selectedRepoId === repoId) {
      setSelectedRepoId(null);
      setActiveSourceId(null);
    }
    await refreshData();
  }

  async function handleAsk(question: string, topK: number) {
    if (!selectedRepoId) return;

    const userMsg: ChatMessage = {
      id: `${Date.now()}-user`,
      role: "user",
      text: question,
    };

    setChatsByRepo((prev) => ({
      ...prev,
      [selectedRepoId]: [...(prev[selectedRepoId] ?? []), userMsg],
    }));

    setQueryLoading(true);
    try {
      const result = await queryRepository(selectedRepoId, question, topK);
      const assistantMsg: ChatMessage = {
        id: `${Date.now()}-assistant`,
        role: "assistant",
        text: result.answer,
        sources: result.sources,
        coverage: result.coverage ?? null,
        meta: {
          embedding_provider: result.embedding_provider,
          llm_provider: result.llm_provider,
          model: result.model,
        },
      };
      setChatsByRepo((prev) => ({
        ...prev,
        [selectedRepoId]: [...(prev[selectedRepoId] ?? []), assistantMsg],
      }));
      setSourcesByRepo((prev) => ({
        ...prev,
        [selectedRepoId]: result.sources,
      }));
      setActiveSourceId(result.sources[0]?.chunk_id ?? null);
    } catch (err) {
      const errMsg: ChatMessage = {
        id: `${Date.now()}-err`,
        role: "assistant",
        text: err instanceof Error ? err.message : "Query failed.",
        error: true,
      };
      setChatsByRepo((prev) => ({
        ...prev,
        [selectedRepoId]: [...(prev[selectedRepoId] ?? []), errMsg],
      }));
    } finally {
      setQueryLoading(false);
    }
  }

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-[#090d16] text-slate-100">
      {/* Top Navbar */}
      <header className="flex h-13 shrink-0 items-center justify-between border-b border-slate-800/80 bg-[#0b101b] px-5 py-2.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600/20 text-indigo-400">
            <ScanSearch className="h-4 w-4" />
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-tight text-slate-100">RepoLens</h1>
            <p className="text-[11px] text-slate-400">AI Codebase Intelligence</p>
          </div>
        </div>

        <div className="flex items-center gap-2 text-[11px]">
          {health ? (
            <div className="flex items-center gap-2 rounded-full border border-slate-800 bg-slate-900/80 px-3 py-1 text-slate-300">
              <span
                className={`h-2 w-2 rounded-full ${
                  health.status === "ok" ? "bg-emerald-400" : "bg-amber-400"
                }`}
              />
              <Database className="h-3 w-3 text-slate-400" />
              <span>pgvector {health.pgvector ? "ready" : "missing"}</span>
              <span className="text-slate-600">|</span>
              <span>
                embed: <strong className="text-indigo-300">{health.embedding_provider}</strong>
              </span>
              <span className="text-slate-600">|</span>
              <span>
                llm: <strong className="text-indigo-300">{health.llm_provider}</strong>
              </span>
            </div>
          ) : (
            <span className="rounded-full border border-rose-500/30 bg-rose-500/10 px-3 py-1 text-rose-300">
              Backend unreachable
            </span>
          )}
        </div>
      </header>

      {/* Main 3-Column Developer Workspace */}
      <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[320px_1fr_440px]">
        <section className="flex min-h-0 flex-col border-r border-slate-800/80 bg-[#0b101b]">
          <ConnectRepoForm onConnect={handleConnect} />
          <RepoSidebar
            repositories={repositories}
            selectedRepoId={selectedRepoId}
            onSelect={(id) => {
              setSelectedRepoId(id);
              const first = sourcesByRepo[id]?.[0]?.chunk_id ?? null;
              setActiveSourceId(first);
            }}
            onReindex={handleConnect}
            onDelete={handleDelete}
          />
        </section>

        <section className="flex min-h-0 flex-col bg-[#090d16]">
          <ChatPanel
            repository={selectedRepo}
            messages={currentMessages}
            loading={queryLoading}
            onAsk={handleAsk}
            onSelectSource={(src) => setActiveSourceId(src.chunk_id)}
          />
        </section>

        <section className="hidden min-h-0 flex-col lg:flex">
          <SourceViewer
            sources={currentSources}
            activeSourceId={activeSourceId}
            onSelectSource={setActiveSourceId}
          />
        </section>
      </main>
    </div>
  );
}
