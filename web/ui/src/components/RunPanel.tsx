import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowDown, ArrowUp, Loader2, Play, Plus, RefreshCw, Square, X } from "lucide-react";
import { api, queryKeys, type Models, type Run, type Rating, type StockMarket, type UniverseStock } from "../api";
import { TERMS } from "../glossary";
import {
  BlockHeading,
  Notice,
  RatingBadge,
  Skeleton,
  StatusBadge,
  btnGhost,
  btnPrimary,
  changeColor,
  cost,
  duration,
  marketCap,
  price,
  signed,
  tokens,
} from "./shared";

// Rough per-stock wall time; the agents make ~15–25 sequential LLM calls.
const MINUTES_PER_STOCK = { full: 4, quick: 3 };

interface ModelChoice {
  provider: string;
  deep: string;
  quick: string;
}

const MODEL_KEY = "ta.modelChoice";

type SortKey = "market_cap" | "price" | "sector" | "score" | "forecast_rank";
type StockRow = UniverseStock & { score: number | null; forecast_rank: number | null; forecast_pct: number | null };
interface Sort {
  key: SortKey;
  desc: boolean;
}
const SORT_LABEL: Record<SortKey, string> = { market_cap: "market cap", price: "price", sector: "sector", score: "score", forecast_rank: "rank" };
// Columns that read naturally from the smallest value.
const ASCENDING_FIRST: SortKey[] = ["sector", "forecast_rank"];

// Missing values always sink to the bottom, whichever the direction.
function sortStocks(stocks: StockRow[], { key, desc }: Sort) {
  return [...stocks].sort((a, b) => {
    const x = a[key];
    const y = b[key];
    if (x == null || x === "") return y == null || y === "" ? 0 : 1;
    if (y == null || y === "") return -1;
    const cmp = typeof x === "string" ? x.localeCompare(y as string) : x - (y as number);
    return (desc ? -cmp : cmp) || a.rank - b.rank;
  });
}

function SortHeader({ label, col, sort, onSort, className, title }: {
  label: string;
  col: SortKey;
  sort: Sort;
  onSort: (key: SortKey) => void;
  className: string;
  title?: string;
}) {
  const active = sort.key === col;
  const Arrow = sort.desc ? ArrowDown : ArrowUp;
  return (
    <th className={className} title={title} aria-sort={active ? (sort.desc ? "descending" : "ascending") : "none"}>
      <button
        type="button"
        onClick={() => onSort(col)}
        className={`inline-flex items-center gap-1 uppercase tracking-widest hover:text-foreground ${active ? "text-foreground" : ""}`}
      >
        {label}
        {active && <Arrow className="h-3 w-3" />}
      </button>
    </th>
  );
}

function loadChoice(): ModelChoice | null {
  try {
    return JSON.parse(localStorage.getItem(MODEL_KEY) ?? "null");
  } catch {
    return null;
  }
}

/** Keeps the saved choice only while it still exists in the catalog. */
function validChoice(models: Models, choice: ModelChoice | null): ModelChoice {
  const provider = models.providers.find((p) => p.key === choice?.provider && p.available);
  if (provider && choice) {
    const deep = provider.deep.some((o) => o.value === choice.deep) ? choice.deep : provider.deep[0].value;
    const quick = provider.quick.some((o) => o.value === choice.quick) ? choice.quick : provider.quick[0].value;
    return { provider: provider.key, deep, quick };
  }
  return models.default;
}

const selectClass =
  "h-8 px-2 text-xs border border-border bg-background focus:outline-none focus:ring-1 focus:ring-ring min-w-0";

function ModelPicker({ models, value, onChange }: { models: Models; value: ModelChoice; onChange: (v: ModelChoice) => void }) {
  const provider = models.providers.find((p) => p.key === value.provider);
  return (
    <div className="border border-border grid grid-cols-1 sm:grid-cols-3 gap-px bg-border">
      <label className="bg-background px-3 py-2 space-y-1">
        <div className="text-[10px] font-mono uppercase tracking-widest text-muted-foreground">Provider</div>
        <select
          value={value.provider}
          onChange={(e) => {
            const next = models.providers.find((p) => p.key === e.target.value)!;
            onChange({ provider: next.key, deep: next.deep[0].value, quick: next.quick[0].value });
          }}
          className={`${selectClass} w-full`}
        >
          {models.providers.map((p) => (
            <option key={p.key} value={p.key} disabled={!p.available}>
              {p.label}{p.available ? "" : " — not set up"}
            </option>
          ))}
        </select>
      </label>
      <label className="bg-background px-3 py-2 space-y-1">
        <div className="text-[10px] font-mono uppercase tracking-widest text-muted-foreground" title="Research manager and portfolio manager — the final calls">
          Deep model · final decisions
        </div>
        <select value={value.deep} onChange={(e) => onChange({ ...value, deep: e.target.value })} className={`${selectClass} w-full`}>
          {provider?.deep.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
        </select>
      </label>
      <label className="bg-background px-3 py-2 space-y-1">
        <div className="text-[10px] font-mono uppercase tracking-widest text-muted-foreground" title="Bull and bear researchers, trader and risk debaters. The four data analysts always use Haiku.">
          Quick model · debate &amp; trader
        </div>
        <select value={value.quick} onChange={(e) => onChange({ ...value, quick: e.target.value })} className={`${selectClass} w-full`}>
          {provider?.quick.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
        </select>
      </label>
    </div>
  );
}

function AddTicker({ onAdded }: { onAdded: (ticker: string) => void }) {
  const qc = useQueryClient();
  const [symbol, setSymbol] = useState("");
  const [market, setMarket] = useState<StockMarket>("CA");
  const add = useMutation({
    mutationFn: () => api.addTicker(symbol.trim(), market),
    onSuccess: (data) => {
      qc.setQueryData(queryKeys.universe, data.universe);
      setSymbol("");
      onAdded(data.ticker);
    },
  });
  return (
    <div className="space-y-2">
      <form
        className="flex items-center gap-2 flex-wrap"
        onSubmit={(e) => {
          e.preventDefault();
          if (symbol.trim() && !add.isPending) add.mutate();
        }}
      >
        <select
          aria-label="Market"
          value={market}
          onChange={(e) => setMarket(e.target.value as StockMarket)}
          className={selectClass}
        >
          <option value="CA">Canada (TSX, TSXV)</option>
          <option value="US">United States</option>
        </select>
        <input
          aria-label="Ticker"
          value={symbol}
          onChange={(e) => setSymbol(e.target.value)}
          placeholder={market === "CA" ? "e.g. WELL" : "e.g. AAPL"}
          maxLength={20}
          autoComplete="off"
          spellCheck={false}
          className={`${selectClass} w-32 font-mono uppercase placeholder:normal-case`}
        />
        <button type="submit" className={btnGhost} disabled={!symbol.trim() || add.isPending}>
          {add.isPending ? <Loader2 className="h-3 w-3 animate-spin" /> : <Plus className="h-3 w-3" />}
          Add ticker
        </button>
        {add.data && !add.isPending && !add.error && (
          <span role="status" className="text-xs text-muted-foreground">
            {add.data.ticker} {add.data.added ? "added and selected" : "is already in the list; selected"}
          </span>
        )}
      </form>
      {add.error && <div role="alert"><Notice label="Error">{(add.error as Error).message}</Notice></div>}
    </div>
  );
}

function StageBar({ run, done, running }: { run: Run; done: number; running: boolean }) {
  return (
    <div className="flex gap-0.5">
      {run.stages.map((s, i) => (
        <div
          key={s.key}
          title={s.label}
          className={`h-1.5 w-5 ${
            i < done ? "bg-green-500" : running && i === done ? "bg-blue-500 animate-pulse" : "bg-muted"
          }`}
        />
      ))}
    </div>
  );
}

function totalTokens(run: Run) {
  return run.items.reduce(
    (sum, i) => ({
      input: sum.input + (i.tokens?.input ?? 0),
      output: sum.output + (i.tokens?.output ?? 0),
      // Stays undefined when no item reports a cost, so older runs show no dollar figure.
      cost_usd: i.tokens?.cost_usd == null ? sum.cost_usd : (sum.cost_usd ?? 0) + i.tokens.cost_usd,
    }),
    { input: 0, output: 0, cost_usd: undefined as number | undefined },
  );
}

export function ActiveRun({ run, onSelect }: { run: Run; onSelect: (ticker: string) => void }) {
  const qc = useQueryClient();
  const cancel = useMutation({
    mutationFn: () => api.cancelRun(run.id),
    onSuccess: () => qc.invalidateQueries({ queryKey: queryKeys.runs }),
  });
  const finished = run.items.filter((i) => i.status === "done").length;
  const active = run.status === "queued" || run.status === "running";

  return (
    <div className="border border-border">
      <div className="flex items-center gap-2 px-3 py-2 bg-muted/50 flex-wrap">
        {active && <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-500" />}
        <span className="text-sm font-medium">
          Run for {run.trade_date}
          {run.quick && <span className="text-[10px] font-mono text-muted-foreground ml-2">QUICK</span>}
        </span>
        <span className="text-xs text-muted-foreground font-mono tabular-nums">
          {finished}/{run.items.length} done · {tokens(totalTokens(run))} tok{cost(totalTokens(run).cost_usd)}
        </span>
        <span className="text-[10px] text-muted-foreground font-mono hidden md:inline">
          {run.config.deep_think_llm}
          {run.config.quick_think_llm !== run.config.deep_think_llm && ` / ${run.config.quick_think_llm}`}
        </span>
        <div className="flex-1" />
        <StatusBadge status={run.status} />
        {active && (
          <button className={btnGhost} onClick={() => cancel.mutate()} disabled={run.cancel_requested || cancel.isPending}>
            <Square className="h-3 w-3" />
            {run.cancel_requested ? "Stopping after current stock" : "Stop"}
          </button>
        )}
      </div>
      {run.error && <div className="px-3 py-2 text-xs text-destructive">{run.error}</div>}
      <table className="w-full text-sm">
        <tbody>
          {run.items.map((item) => {
            const stage = run.stages.find((s) => s.key === item.stage);
            return (
              <tr
                key={item.ticker}
                className={`border-t border-border ${item.status === "done" ? "hover:bg-accent/30 cursor-pointer" : ""}`}
                onClick={() => item.status === "done" && onSelect(item.ticker)}
              >
                <td className="px-3 py-1.5 font-mono text-sm font-medium w-28">{item.ticker}</td>
                <td className="px-3 py-1.5">
                  <StageBar run={run} done={item.stages_done} running={item.status === "running"} />
                </td>
                <td className="px-3 py-1.5 text-[11px] text-muted-foreground hidden sm:table-cell">
                  {item.status === "running" ? stage?.label : item.status === "failed" ? (
                    <span className="text-destructive truncate block max-w-[320px]" title={item.error}>{item.error}</span>
                  ) : null}
                </td>
                <td className="px-3 py-1.5 text-xs font-mono tabular-nums text-muted-foreground hidden md:table-cell">
                  {item.cached ? "cached" : item.started_at && item.finished_at ? duration(Math.round(item.finished_at - item.started_at)) : ""}
                </td>
                <td
                  className="px-3 py-1.5 text-xs font-mono tabular-nums text-muted-foreground hidden md:table-cell"
                  title={item.tokens ? `${item.tokens.calls} LLM calls · ${item.tokens.input.toLocaleString()} in / ${item.tokens.output.toLocaleString()} out` : undefined}
                >
                  {item.tokens && (item.status === "running" || item.status === "done") ? `${tokens(item.tokens)} tok` : ""}
                </td>
                <td className="px-3 py-1.5 text-right">
                  {item.rating ? <RatingBadge rating={item.rating} /> : <StatusBadge status={item.status} />}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function RunPanel({ activeRun, onSelect }: { activeRun: Run | null; onSelect: (ticker: string) => void }) {
  const qc = useQueryClient();
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [sector, setSector] = useState("all");
  const [sort, setSort] = useState<Sort>({ key: "market_cap", desc: true });
  const [tradeDate, setTradeDate] = useState(() => new Date().toISOString().slice(0, 10));
  const [quick, setQuick] = useState(false);
  const [force, setForce] = useState(false);
  const [reuseFundamentals, setReuseFundamentals] = useState(true);
  const [choice, setChoice] = useState<ModelChoice | null>(null);

  const models = useQuery({ queryKey: queryKeys.models, queryFn: api.models, staleTime: Infinity });
  useEffect(() => {
    if (models.data && !choice) setChoice(validChoice(models.data, loadChoice()));
  }, [models.data, choice]);
  const updateChoice = (next: ModelChoice) => {
    setChoice(next);
    try {
      localStorage.setItem(MODEL_KEY, JSON.stringify(next));
    } catch {
      /* private mode */
    }
  };

  const universe = useQuery({ queryKey: queryKeys.universe, queryFn: () => api.universe(), staleTime: Infinity });
  const analyses = useQuery({ queryKey: queryKeys.analyses, queryFn: api.analyses });
  const refresh = useMutation({
    mutationFn: () => api.universe(true),
    onSuccess: (data) => qc.setQueryData(queryKeys.universe, data),
  });
  const remove = useMutation({
    mutationFn: api.removeTicker,
    onSuccess: (data, ticker) => {
      qc.setQueryData(queryKeys.universe, data);
      setSelected((prev) => new Set([...prev].filter((t) => t !== ticker)));
    },
  });
  const start = useMutation({
    mutationFn: () => {
      const stocks = universe.data?.stocks.filter((s) => selected.has(s.ticker)) ?? [];
      return api.createRun({
        tickers: stocks.map((s) => ({ ticker: s.ticker, company: s.company })),
        trade_date: tradeDate,
        quick,
        provider: choice!.provider,
        deep_model: choice!.deep,
        quick_model: choice!.quick,
        force,
        reuse_fundamentals: reuseFundamentals,
      });
    },
    onSuccess: () => {
      setSelected(new Set());
      qc.invalidateQueries({ queryKey: queryKeys.runs });
    },
  });

  const lastRating = useMemo(() => {
    const map = new Map<string, { rating: Rating; date: string; score: number | null; rank: number | null; pct: number | null }>();
    analyses.data?.analyses.forEach((a) =>
      map.set(a.ticker, {
        rating: a.rating,
        date: a.trade_date,
        score: a.score ?? null,
        rank: a.forecast_rank ?? null,
        pct: a.forecast?.expected_pct ?? null,
      }),
    );
    return map;
  }, [analyses.data]);
  const lastDate = useMemo(() => {
    const map = new Map<string, string>();
    // Mirrors the server: results with data gaps are re-run, not reused.
    analyses.data?.analyses.forEach((a) => a.warnings.length === 0 && map.set(a.ticker, a.trade_date));
    return map;
  }, [analyses.data]);

  const stocks = universe.data?.stocks ?? [];
  const sectors = useMemo(() => [...new Set(stocks.map((s) => s.sector).filter(Boolean))].sort(), [stocks]);
  const visible = useMemo(() => {
    const rows = stocks
      .filter((s) => sector === "all" || s.sector === sector)
      .map((s) => {
        const last = lastRating.get(s.ticker);
        return { ...s, score: last?.score ?? null, forecast_rank: last?.rank ?? null, forecast_pct: last?.pct ?? null };
      });
    return sortStocks(rows, sort);
  }, [stocks, sector, sort, lastRating]);
  // Same column flips direction; a new one starts biggest-first unless it reads better the other way.
  const onSort = (key: SortKey) =>
    setSort((prev) => (prev.key === key ? { key, desc: !prev.desc } : { key, desc: !ASCENDING_FIRST.includes(key) }));
  const busy = activeRun != null && (activeRun.status === "queued" || activeRun.status === "running");

  const toggle = (ticker: string) =>
    setSelected((prev) => {
      const next = new Set(prev);
      next.has(ticker) ? next.delete(ticker) : next.add(ticker);
      return next;
    });

  const onAdded = (ticker: string) => {
    setSelected((prev) => new Set(prev).add(ticker));
    setSector("all"); // a sector filter could hide the new row
  };
  const customCount = stocks.filter((s) => s.custom).length;

  const estimate = selected.size * MINUTES_PER_STOCK[quick ? "quick" : "full"];
  const alreadyDone = [...selected].filter((t) => lastDate.get(t) === tradeDate).length;

  return (
    <div className="space-y-4">
      {activeRun && <ActiveRun run={activeRun} onSelect={onSelect} />}

      <div className="space-y-3">
        <BlockHeading title={universe.data ? `${universe.data.name}${customCount ? ` + ${customCount} added` : ""} · by ${SORT_LABEL[sort.key]}` : "Universe"}>
          <button className={btnGhost} onClick={() => refresh.mutate()} disabled={refresh.isPending}>
            <RefreshCw className={`h-3 w-3 ${refresh.isPending ? "animate-spin" : ""}`} />
            Refresh prices
          </button>
        </BlockHeading>

        {models.data && choice && <ModelPicker models={models.data} value={choice} onChange={updateChoice} />}

        <div className="flex items-center gap-x-4 gap-y-1.5 flex-wrap text-xs text-muted-foreground">
          <label
            className="flex items-center gap-1.5"
            title="Skips the aggressive/conservative/neutral risk debate. Faster and cheaper, but the risk case is thinner."
          >
            <input type="checkbox" checked={quick} onChange={(e) => setQuick(e.target.checked)} />
            Quick (skip risk debate)
          </label>
          <label className="flex items-center gap-1.5" title="Fundamentals only change on earnings; reuse a report from the last 7 days instead of re-running that analyst.">
            <input type="checkbox" checked={reuseFundamentals} onChange={(e) => setReuseFundamentals(e.target.checked)} />
            Reuse fundamentals &lt; 7 days old
          </label>
          <label className="flex items-center gap-1.5" title="By default a stock already analysed for this date is skipped and its saved result reused.">
            <input type="checkbox" checked={force} onChange={(e) => setForce(e.target.checked)} />
            Force re-run (ignore saved results)
          </label>
        </div>

        <AddTicker onAdded={onAdded} />

        <div className="flex items-center gap-2 flex-wrap">
          <button
            className={btnGhost}
            onClick={() => setSelected(new Set(stocks.slice(0, 10).map((s) => s.ticker)))}
            disabled={stocks.length === 0}
          >
            Top 10 by cap
          </button>
          <button className={btnGhost} onClick={() => setSelected(new Set())} disabled={selected.size === 0}>
            Clear
          </button>
          <select
            value={sector}
            onChange={(e) => setSector(e.target.value)}
            className="h-8 px-2 text-xs border border-border bg-background focus:outline-none focus:ring-1 focus:ring-ring"
          >
            <option value="all">All sectors</option>
            {sectors.map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
          <div className="flex-1" />
          <label className="flex items-center gap-1.5 text-xs text-muted-foreground">
            As of
            <input
              type="date"
              value={tradeDate}
              max={new Date().toISOString().slice(0, 10)}
              onChange={(e) => setTradeDate(e.target.value)}
              className="h-8 px-2 text-xs font-mono border border-border bg-background focus:outline-none focus:ring-1 focus:ring-ring"
            />
          </label>
          <button
            className={btnPrimary}
            onClick={() => start.mutate()}
            disabled={selected.size === 0 || busy || start.isPending || !choice}
            title={busy ? "Wait for the current run to finish" : undefined}
          >
            <Play className="h-3 w-3" />
            Analyze {selected.size || ""} {selected.size === 1 ? "stock" : "stocks"}
          </button>
        </div>

        {selected.size > 0 && (
          <Notice label="Estimate">
            Up to {estimate} minutes, one stock at a time, on {choice?.quick}
            {choice && choice.deep !== choice.quick && ` (final calls on ${choice.deep})`}.
            {!force && alreadyDone > 0 && ` ${alreadyDone} already analysed for ${tradeDate} will be reused at no cost.`}
          </Notice>
        )}
        {remove.error && <Notice label="Error">{(remove.error as Error).message}</Notice>}
        {start.error && <Notice label="Error">{(start.error as Error).message}</Notice>}

        {universe.isLoading ? (
          <Skeleton />
        ) : universe.error ? (
          <Notice label="Error">Could not load the TSX 60 list: {(universe.error as Error).message}</Notice>
        ) : (
          <div className="border border-border overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="bg-accent/20 text-[10px] font-mono uppercase tracking-widest text-muted-foreground">
                  <th className="px-3 py-2 w-8" />
                  <th className="px-3 py-2 text-left font-medium">#</th>
                  <th className="px-3 py-2 text-left font-medium">Ticker</th>
                  <SortHeader label="Sector" col="sector" sort={sort} onSort={onSort} className="px-3 py-2 text-left font-medium hidden lg:table-cell" />
                  <SortHeader label="Mkt cap" col="market_cap" sort={sort} onSort={onSort} className="px-3 py-2 text-left font-medium hidden sm:table-cell" />
                  <SortHeader label="Price" col="price" sort={sort} onSort={onSort} className="px-3 py-2 text-left font-medium" />
                  <th className="px-3 py-2 text-left font-medium hidden sm:table-cell">Day</th>
                  <th className="px-3 py-2 text-left font-medium hidden md:table-cell">Last rating</th>
                  <th className="px-3 py-2 text-left font-medium hidden md:table-cell">Last rating date</th>
                  <SortHeader label="Score" col="score" sort={sort} onSort={onSort} title={TERMS.score} className="px-3 py-2 text-left font-medium hidden md:table-cell" />
                  <SortHeader label="Rank" col="forecast_rank" sort={sort} onSort={onSort} title={TERMS.forecastRank} className="px-3 py-2 text-left font-medium hidden md:table-cell" />
                </tr>
              </thead>
              <tbody>
                {visible.map((s) => (
                  <tr
                    key={s.ticker}
                    onClick={() => toggle(s.ticker)}
                    className={`border-t border-border cursor-pointer transition-colors ${
                      selected.has(s.ticker) ? "bg-accent/50" : "hover:bg-accent/30"
                    }`}
                  >
                    <td className="px-3 py-2">
                      <input type="checkbox" checked={selected.has(s.ticker)} readOnly className="pointer-events-none" />
                    </td>
                    <td className="px-3 py-2 text-xs font-mono tabular-nums text-muted-foreground">{s.rank}</td>
                    <td className="px-3 py-2">
                      <div className="flex items-center gap-1 font-mono text-sm font-medium">
                        {s.ticker}
                        {s.custom && (
                          <button
                            type="button"
                            aria-label={`Remove ${s.ticker} from the list`}
                            title="Remove from this list. Saved ratings are kept."
                            disabled={remove.isPending}
                            onClick={(e) => {
                              e.stopPropagation();
                              remove.mutate(s.ticker);
                            }}
                            className="p-1 text-muted-foreground hover:text-foreground"
                          >
                            <X className="h-3 w-3" />
                          </button>
                        )}
                      </div>
                      <div className="text-[11px] text-muted-foreground truncate max-w-[200px]">{s.company}</div>
                    </td>
                    <td className="px-3 py-2 text-[11px] text-muted-foreground hidden lg:table-cell">{s.sector}</td>
                    <td className="px-3 py-2 text-xs font-mono tabular-nums hidden sm:table-cell">{marketCap(s.market_cap, s.currency)}</td>
                    <td className="px-3 py-2 text-xs font-mono tabular-nums">{price(s.price, s.currency)}</td>
                    <td className={`px-3 py-2 text-xs font-mono tabular-nums hidden sm:table-cell ${changeColor(s.change_pct)}`}>
                      {signed(s.change_pct)}
                    </td>
                    <td className="px-3 py-2 hidden md:table-cell">
                      {lastRating.has(s.ticker) ? (
                        <RatingBadge rating={lastRating.get(s.ticker)!.rating} />
                      ) : (
                        <span className="text-xs text-muted-foreground">—</span>
                      )}
                    </td>
                    <td className="px-3 py-2 text-xs font-mono tabular-nums text-muted-foreground whitespace-nowrap hidden md:table-cell">
                      {lastRating.get(s.ticker)?.date ?? "—"}
                    </td>
                    <td className="px-3 py-2 text-xs font-mono tabular-nums whitespace-nowrap hidden md:table-cell">
                      {s.score == null ? (
                        <span className="text-muted-foreground">—</span>
                      ) : (
                        <>
                          {Math.round(s.score)}
                          <span className="ml-2 text-muted-foreground">{signed(s.forecast_pct)}</span>
                        </>
                      )}
                    </td>
                    <td className="px-3 py-2 text-xs font-mono tabular-nums text-muted-foreground hidden md:table-cell">
                      {s.forecast_rank ?? "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
