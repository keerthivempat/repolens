export type RepositoryStatus = "pending" | "cloning" | "indexing" | "ready" | "failed";

export interface Repository {
  id: string;
  url: string;
  owner: string;
  name: string;
  default_branch: string | null;
  commit_sha: string | null;
  status: RepositoryStatus;
  error_message: string | null;
  file_count: number;
  chunk_count: number;
  total_chunks: number;
  embedded_chunks: number;
  retry_count: number;
  progress_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface SourceReference {
  chunk_id: string;
  file_path: string;
  language: string;
  start_line: number;
  end_line: number;
  similarity: number;
  content: string;
  match_type?: "semantic" | "keyword" | "hybrid";
  matched_terms?: string[];
}

export interface RetrievalCoverage {
  indexed_files: number;
  repository_files: number;
  indexed_chunks: number;
  repository_chunks: number;
  semantic_chunks_inspected: number;
  keyword_search_executed: boolean;
  search_terms: string[];
  keyword_matched_chunks: number;
  keyword_matched_files: string[];
  is_complete_coverage: boolean;
  assessment:
    | "confirmed_evidence_candidates"
    | "no_evidence_in_inspected_files"
    | "insufficient_coverage";
}

export interface QueryResponse {
  repository_id: string;
  question: string;
  answer: string;
  sources: SourceReference[];
  coverage?: RetrievalCoverage | null;
  embedding_provider: string;
  llm_provider: string;
  model: string;
}

export interface HealthStatus {
  status: string;
  database: string;
  pgvector: boolean;
  embedding_provider: string;
  llm_provider: string;
  embedding_dimension: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  sources?: SourceReference[];
  coverage?: RetrievalCoverage | null;
  meta?: {
    embedding_provider: string;
    llm_provider: string;
    model: string;
  };
  error?: boolean;
}
