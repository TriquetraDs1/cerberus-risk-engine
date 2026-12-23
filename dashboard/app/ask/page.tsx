import type { Metadata } from "next";
import { AskCerberus } from "@/components/AskCerberus";
import { PageHeader } from "@/components/PageHeader";

export const metadata: Metadata = { title: "Ask Cerberus" };

export default function AskPage() {
  return (
    <div className="flex flex-col h-full min-h-0">
      <PageHeader
        title="Ask Cerberus"
        subtitle="Question the engine about what it is doing, why it decided something, and how far to trust it. It reads the engine's own records and documents, and it cannot change anything."
      />
      <AskCerberus />
    </div>
  );
}
