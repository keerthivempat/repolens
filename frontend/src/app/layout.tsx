import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RepoLens — AI Codebase Intelligence",
  description: "Index public GitHub repositories and ask grounded questions with file & line citations.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen antialiased selection:bg-indigo-500/30">{children}</body>
    </html>
  );
}
