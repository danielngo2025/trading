import { useState } from "react";
import { ChevronRight, History as HistoryIcon } from "lucide-react";
import type { Run } from "../api";
import { StatusBadge, EmptyState, duration } from "./shared";
import { ActiveRun } from "./RunPanel";

function when(ts: number): string {
  return new Date(ts * 1000).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function History({ runs, onSelect }: { runs: Run[]; onSelect: (ticker: string) => void }) {
  const [open, setOpen] = useState<string | null>(null);

  if (runs.length === 0) return <EmptyState icon={HistoryIcon} message="No runs yet." />;

  return (
    <div className="border border-border">
      {runs.map((run) => {
        const done = run.items.filter((i) => i.status === "done").length;
        return (
          <div key={run.id} className="border-t border-border first:border-t-0">
            <button
              aria-expanded={open === run.id}
              onClick={() => setOpen(open === run.id ? null : run.id)}
              className="w-full flex items-center gap-3 px-3 py-2 text-left hover:bg-accent/30 transition-colors flex-wrap"
            >
              <ChevronRight className={`h-3.5 w-3.5 text-muted-foreground transition-transform ${open === run.id ? "rotate-90" : ""}`} />
              <span className="text-xs font-mono tabular-nums w-36 whitespace-nowrap">{when(run.created_at)}</span>
              <span className="text-xs text-muted-foreground font-mono">as of {run.trade_date}</span>
              <span className="text-xs text-muted-foreground">
                {done}/{run.items.length} stocks{run.quick ? " · quick" : ""}
              </span>
              <div className="flex-1" />
              <StatusBadge status={run.status} />
            </button>
            {open === run.id && (
              <div className="px-3 pb-3">
                <ActiveRun run={run} onSelect={onSelect} />
                {run.items[0]?.started_at && run.items.at(-1)?.finished_at && (
                  <p className="text-[11px] text-muted-foreground mt-1.5">
                    Total {duration(Math.round(run.items.at(-1)!.finished_at! - run.items[0].started_at!))}
                  </p>
                )}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
