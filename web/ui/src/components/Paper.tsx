import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { RefreshCw, ShoppingCart } from "lucide-react";
import {
  api, queryKeys,
  type AnalysisSummary, type PaperAccount, type PaperOrder, type PaperPoint, type PaperPosition, type Rating, type StockMarket,
} from "../api";
import type { Series } from "./Charts";
import { EquityChart, Stat } from "./Simulation";
import {
  BlockHeading, InfoTip, MARKET_NAME, Notice, RATING_ORDER, RatingBadge, Segmented, Skeleton, SortHeader,
  btn, btnGhost, btnPrimary, changeColor, daysSince, marketOf, nextSort, price, signed, sortRows, useMarket,
  type Sort,
} from "./shared";
import { RATING_SCALE, TERMS } from "../glossary";

const STALE_DAYS = 7;
const field = "h-8 px-2 text-xs border border-border bg-background tabular-nums focus:outline-none focus:ring-1 focus:ring-ring";
const head = "text-[10px] font-mono uppercase tracking-widest text-muted-foreground";
const cad = (v: number) => v.toLocaleString("en-CA", { style: "currency", currency: "CAD" });
const gain = (v: number) => `${v > 0 ? "+" : ""}${cad(v)}`;
const count = (v: number) => v.toLocaleString("en-CA", { maximumFractionDigits: 4 });

const SERIES: Series<PaperPoint>[] = [
  { key: "account", label: "Your picks", className: "stroke-foreground" },
  { key: "index", label: "Same money in the index", className: "stroke-chart-1", dashed: true },
];

type Filter = "positive" | "all";
type SortKey = "ticker" | "rating" | "score" | "price" | "trade_date";
const SORT_VALUE: Record<SortKey, (a: AnalysisSummary) => string | number | null | undefined> = {
  ticker: (a) => a.ticker,
  rating: (a) => RATING_ORDER[a.rating],
  score: (a) => a.score,
  price: (a) => a.quote.price,
  trade_date: (a) => a.trade_date,
};

/** Every change returns the whole account, so the page updates without a second request. */
function useAccountChange<T>(change: (input: T) => Promise<PaperAccount>, onDone?: () => void) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: change,
    onSuccess: (account) => {
      qc.setQueryData(queryKeys.paper(account.market), account);
      onDone?.();
    },
  });
}

const usePaper = (market: StockMarket) =>
  useQuery({ queryKey: queryKeys.paper(market), queryFn: () => api.paper(market), refetchInterval: 5 * 60_000 });

function Failure({ error }: { error: Error | null }) {
  return error ? <p role="alert" className="text-xs text-destructive">{error.message}</p> : null;
}

function Summary({ account }: { account: PaperAccount }) {
  const { review, starting_cash: start } = account;
  const share = (v: number) => signed((v / start) * 100, 2);
  return (
    <div className="grid grid-cols-2 md:grid-cols-5 gap-2">
      <Stat label="Account value" help={TERMS.myEquity} value={cad(account.equity)} sub={`from ${cad(start)}`} />
      <Stat label="Profit / loss" help={TERMS.pnl} value={gain(account.pnl)} tone={changeColor(account.pnl)}
        sub={`${share(account.pnl)} · ${cad(account.costs)} in costs`} />
      <Stat label="Index instead" help={TERMS.myIndex} value={gain(account.index_pnl)} tone={changeColor(account.index_pnl)}
        sub={share(account.index_pnl)} />
      <Stat label="Cash to spend" help={TERMS.myCash} value={cad(account.available_cash)}
        sub={account.reserved ? `${cad(account.reserved)} set aside` : undefined} />
      <Stat label="1-month result" help={TERMS.myReview}
        value={review?.pnl != null ? gain(review.pnl) : review ? `Due ${review.due}` : "Not started"}
        tone={changeColor(review?.pnl ?? null)}
        sub={review?.index_pnl != null ? `index ${gain(review.index_pnl)}` : review ? `started ${review.started}` : "starts with your first trade"} />
    </div>
  );
}

/** Both accounts are in CAD, so the results compare directly. Clicking a card opens that account. */
function MarketCard({ market, active, onClick }: { market: StockMarket; active: boolean; onClick: () => void }) {
  const { data: account, error } = usePaper(market);
  const started = account && account.trades.length > 0;
  const share = (v: number) => `${gain(v)} (${signed((v / account!.starting_cash) * 100, 2)})`;
  return (
    <button type="button" aria-pressed={active} onClick={onClick}
      className={`border px-3 py-2 text-left space-y-1 transition-colors ${active ? "border-foreground bg-accent/50" : "border-border hover:bg-accent/30"}`}>
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-sm font-medium">{MARKET_NAME[market]}</span>
        {started && <span className="text-[11px] text-muted-foreground tabular-nums">since {account.trades[0].date}</span>}
      </div>
      {error ? <div className="text-xs text-destructive">{error.message}</div>
        : !account ? <div className="text-xs text-muted-foreground">Loading…</div>
        : !started ? <div className="text-xs text-muted-foreground">{account.pending.length ? `${account.pending.length} waiting for the next open` : "No trades yet"} · {cad(account.available_cash)} to spend</div>
        : (
          <>
            <div className={`text-lg font-medium tabular-nums ${changeColor(account.pnl)}`}>{share(account.pnl)}</div>
            <div className="text-[11px] text-muted-foreground tabular-nums">
              {market === "US" ? "SPY" : "XIU"} index instead {share(account.index_pnl)} · {cad(account.equity - account.cash)} in stocks
            </div>
          </>
        )}
    </button>
  );
}

function PickStocks({ account, rated, onSelect }: {
  account: PaperAccount;
  rated: AnalysisSummary[];
  onSelect: (ticker: string) => void;
}) {
  const [filter, setFilter] = useState<Filter>("positive");
  const [sort, setSort] = useState<Sort<SortKey>>({ key: "score", desc: true });
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [amount, setAmount] = useState("5000");
  const buy = useAccountChange(
    (tickers: string[]) => api.paperOrders(account.market, tickers.map((ticker): PaperOrder => ({ ticker, side: "BUY", amount: Number(amount) }))),
    () => setPicked(new Set()),
  );

  const held = new Set(account.positions.map((p) => p.ticker));
  const rows = sortRows(
    rated.filter((a) => filter === "all" || a.rating === "BUY" || a.rating === "OVERWEIGHT" || picked.has(a.ticker)),
    SORT_VALUE[sort.key], sort.desc, (x, y) => x.ticker.localeCompare(y.ticker),
  );
  const onSort = (key: SortKey) => setSort((prev) => nextSort(prev, key, ["ticker", "rating"]));
  const toggle = (ticker: string) => setPicked((prev) => {
    const next = new Set(prev);
    if (!next.delete(ticker)) next.add(ticker);
    return next;
  });
  const total = picked.size * Number(amount);
  const tooMuch = total > account.available_cash + 0.005;
  const th = "px-3 py-2 text-left font-medium";

  return (
    <div className="space-y-2">
      <BlockHeading title="Pick stocks to buy">
        <Segmented options={[{ key: "positive", label: "Buy & Overweight" }, { key: "all", label: "All rated" }]}
          value={filter} onChange={setFilter} />
      </BlockHeading>
      <div className="border border-border overflow-auto max-h-96">
        <table className="w-full text-xs">
          <thead className="sticky top-0 bg-background">
            <tr className={head}>
              <th className="w-8 px-3 py-2"><span className="sr-only">Pick</span></th>
              <SortHeader label="Ticker" col="ticker" sort={sort} onSort={onSort} className={th} />
              <SortHeader label="Rating" col="rating" sort={sort} onSort={onSort} help={RATING_SCALE} className={th} />
              <SortHeader label="Score" col="score" sort={sort} onSort={onSort} help={TERMS.score} className={th} />
              <SortHeader label="Price when rated" col="price" sort={sort} onSort={onSort} className={`${th} hidden sm:table-cell`} />
              <SortHeader label="Rated" col="trade_date" sort={sort} onSort={onSort} className={th} />
            </tr>
          </thead>
          <tbody className="tabular-nums">
            {rows.map((a) => {
              const stale = daysSince(a.trade_date) > STALE_DAYS;
              return (
                <tr key={a.ticker} className="border-t border-border hover:bg-accent/30">
                  <td className="px-3 py-1.5">
                    <input type="checkbox" aria-label={`Pick ${a.ticker}`} checked={picked.has(a.ticker)} onChange={() => toggle(a.ticker)} />
                  </td>
                  <td className="px-3 py-1.5">
                    <button onClick={() => onSelect(a.ticker)} className="font-mono font-medium hover:underline">{a.ticker}</button>
                    {held.has(a.ticker) && <span className="ml-1.5 text-[10px] text-muted-foreground">owned</span>}
                    <div className="text-[11px] text-muted-foreground truncate max-w-[200px]">{a.company}</div>
                  </td>
                  <td className="px-3 py-1.5"><RatingBadge rating={a.rating} /></td>
                  <td className="px-3 py-1.5 font-mono">{a.score == null ? "—" : Math.round(a.score)}</td>
                  <td className="px-3 py-1.5 font-mono hidden sm:table-cell">{price(a.quote.price, a.quote.currency)}</td>
                  <td className={`px-3 py-1.5 font-mono whitespace-nowrap ${stale ? "text-destructive" : ""}`}>
                    {a.trade_date}{stale && " · old, re-run first"}
                  </td>
                </tr>
              );
            })}
            {rows.length === 0 && (
              <tr className="border-t border-border">
                <td colSpan={6} className="px-3 py-8 text-center text-muted-foreground">
                  {rated.length ? "Nothing is rated Buy or Overweight. Show all rated stocks to pick from the rest." : `No rated stocks in ${account.market === "US" ? "the United States" : "Canada"} yet. Rate some under Run first.`}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <form className="flex items-center gap-3 flex-wrap text-xs" onSubmit={(e) => { e.preventDefault(); buy.mutate([...picked]); }}>
        <label className="flex items-center gap-1.5">
          CAD per stock
          <input type="number" min="1" step="any" required value={amount} onChange={(e) => setAmount(e.target.value)} className={`${field} w-28`} />
        </label>
        <span className={tooMuch ? "text-destructive" : "text-muted-foreground"}>
          {picked.size} picked · {cad(total)} of {cad(account.available_cash)}
        </span>
        <div className="flex-1" />
        <span className="inline-flex items-center text-muted-foreground">When does it trade?<InfoTip text={TERMS.myFill} /></span>
        <button type="submit" className={btnPrimary} disabled={!picked.size || !(total > 0) || tooMuch || buy.isPending}>
          <ShoppingCart className="h-3 w-3" /> {buy.isPending ? "Placing…" : `Buy ${picked.size || ""} with paper money`}
        </button>
      </form>
      <Failure error={buy.error} />
    </div>
  );
}

function PositionRow({ p, market, now, onSelect }: { p: PaperPosition; market: StockMarket; now?: Rating; onSelect: (ticker: string) => void }) {
  const [shares, setShares] = useState("");
  const sell = useAccountChange(
    (n: number) => api.paperOrders(market, [{ ticker: p.ticker, side: "SELL", shares: n }]),
    () => setShares(""),
  );
  return (
    <tr className="border-t border-border">
      <td className="px-3 py-1.5">
        <button onClick={() => onSelect(p.ticker)} className="font-mono font-medium hover:underline">{p.ticker}</button>
        <div className="text-[11px] text-muted-foreground truncate max-w-[160px]">{p.company}</div>
      </td>
      <td className="px-3 py-1.5 whitespace-nowrap">
        {p.bought_rating && <RatingBadge rating={p.bought_rating} />}
        {now && now !== p.bought_rating && <> → <RatingBadge rating={now} /></>}
      </td>
      <td className="px-3 py-1.5 text-right">{count(p.shares)}</td>
      <td className="px-3 py-1.5 text-right">{cad(p.avg_cost)}</td>
      <td className="px-3 py-1.5 text-right">{cad(p.price)}</td>
      <td className="px-3 py-1.5 text-right">{cad(p.value)}</td>
      <td className={`px-3 py-1.5 text-right whitespace-nowrap ${changeColor(p.pnl)}`}>{gain(p.pnl)} ({signed(p.pnl_pct)})</td>
      <td className="px-3 py-1.5">
        {p.available > 0 ? (
          <form className="flex items-center justify-end gap-1.5"
            onSubmit={(e) => { e.preventDefault(); sell.mutate(shares ? Number(shares) : p.available); }}>
            <input type="number" min="0" max={p.available} step="any" placeholder={`all ${count(p.available)}`} value={shares}
              aria-label={`${p.ticker} shares to sell`} onChange={(e) => setShares(e.target.value)} className={`${field} w-24`} />
            <button type="submit" className={btnGhost} disabled={sell.isPending}>Sell</button>
          </form>
        ) : <p className="text-right text-muted-foreground">Sale waiting</p>}
        <Failure error={sell.error} />
      </td>
    </tr>
  );
}

function Positions({ account, rated, onSelect }: {
  account: PaperAccount;
  rated: AnalysisSummary[];
  onSelect: (ticker: string) => void;
}) {
  if (!account.positions.length) return <p className="text-xs text-muted-foreground">You don&apos;t own any stocks yet.</p>;
  const ratingNow = new Map(rated.map((a) => [a.ticker, a.rating]));
  return (
    <div className="border border-border overflow-x-auto">
      <table className="w-full text-xs tabular-nums">
        <thead className={head}>
          <tr>
            <th className="text-left px-3 py-2">Ticker</th>
            <th className="text-left px-3 py-2"><span className="inline-flex items-center">Rating<InfoTip text={TERMS.ratingChange} /></span></th>
            <th className="text-right px-3 py-2">Shares</th>
            <th className="text-right px-3 py-2">Avg cost</th>
            <th className="text-right px-3 py-2">Price (CAD)</th>
            <th className="text-right px-3 py-2">Value</th>
            <th className="text-right px-3 py-2">Profit / loss</th>
            <th className="text-right px-3 py-2">Sell</th>
          </tr>
        </thead>
        <tbody>
          {account.positions.map((p) => <PositionRow key={p.ticker} p={p} market={account.market} now={ratingNow.get(p.ticker)} onSelect={onSelect} />)}
        </tbody>
      </table>
    </div>
  );
}

function Waiting({ account }: { account: PaperAccount }) {
  const cancel = useAccountChange((id: string) => api.paperCancel(account.market, id));
  if (!account.pending.length) return null;
  return (
    <div className="space-y-2">
      <BlockHeading title="Waiting for the next market open" help={TERMS.myFill} />
      <div className="border border-border divide-y divide-border text-xs">
        {account.pending.map((o) => (
          <div key={o.id} className="flex items-center gap-3 px-3 py-1.5">
            <span className="font-mono font-medium">{o.ticker}</span>
            <span>{o.side === "BUY" ? `Buy ${cad(o.amount ?? 0)}` : `Sell ${count(o.shares ?? 0)} shares`}</span>
            <div className="flex-1" />
            <button className={btnGhost} aria-label={`Cancel ${o.ticker} order`} disabled={cancel.isPending} onClick={() => cancel.mutate(o.id)}>Cancel</button>
          </div>
        ))}
      </div>
      <Failure error={cancel.error} />
    </div>
  );
}

function Trades({ account }: { account: PaperAccount }) {
  if (!account.trades.length && !account.skipped.length) return null;
  return (
    <div className="space-y-2">
      <BlockHeading title="Your trades" />
      <div className="border border-border overflow-auto max-h-96">
        <table className="w-full text-xs tabular-nums">
          <tbody>
            {[...account.trades].reverse().map((t) => (
              <tr key={t.id} className="border-t border-border first:border-t-0">
                <td className="px-3 py-1.5 font-mono">{t.date}</td>
                <td className="px-3 py-1.5 font-mono font-medium">{t.ticker}</td>
                <td className="px-3 py-1.5">{t.rating && <RatingBadge rating={t.rating} />}</td>
                <td className="px-3 py-1.5">{t.side === "BUY" ? "Bought" : "Sold"} {count(t.shares)} @ {cad(t.price)}</td>
                <td className={`px-3 py-1.5 text-right ${changeColor(t.gain)}`}>{t.gain != null && gain(t.gain)}</td>
                <td className="px-3 py-1.5 text-right text-muted-foreground">cost {cad(t.cost)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {account.skipped.map((s) => (
        <p key={s.id} className="text-xs text-muted-foreground">{s.date}: {s.ticker} {s.side.toLowerCase()} did not trade ({s.reason}).</p>
      ))}
    </div>
  );
}

function StartOver({ account }: { account: PaperAccount }) {
  const [cash, setCash] = useState(String(account.starting_cash));
  const [confirming, setConfirming] = useState(false);
  const used = account.trades.length + account.pending.length + account.skipped.length > 0;
  const reset = useAccountChange((amount: number) => api.paperReset(account.market, amount), () => setConfirming(false));
  return (
    <form className="flex items-center gap-3 flex-wrap text-xs border border-border px-3 py-2"
      onSubmit={(e) => {
        e.preventDefault();
        if (used && !confirming) setConfirming(true);
        else reset.mutate(Number(cash));
      }}>
      <label className="flex items-center gap-1.5">
        Starting cash (CAD)
        <input type="number" min="100" max="100000000" step="any" required value={cash} onChange={(e) => setCash(e.target.value)} className={`${field} w-32`} />
      </label>
      <button type="submit" className={btnGhost} disabled={reset.isPending}>
        {confirming ? "Yes, start over" : used ? "Start over" : "Set cash"}
      </button>
      {confirming && (
        <>
          <button type="button" className={btn} onClick={() => setConfirming(false)}>Keep going</button>
          <span className="text-muted-foreground">This clears your {MARKET_NAME[account.market]} trades only; a copy is kept in results/web/paper_archive.</span>
        </>
      )}
      <Failure error={reset.error} />
    </form>
  );
}

export function Paper({ onSelect }: { onSelect: (ticker: string) => void }) {
  const [market, setMarket] = useMarket("ta.paperMarket");
  const paper = usePaper(market);
  const analyses = useQuery({ queryKey: queryKeys.analyses, queryFn: api.analyses });
  const refresh = useAccountChange((target: StockMarket) => api.paper(target, true));
  const rated = useMemo(() => (analyses.data?.analyses ?? []).filter((a) => a.rating !== "UNKNOWN" && marketOf(a.ticker) === market), [analyses.data, market]);
  const account = paper.data;

  return (
    <div className="space-y-4">
      <div className="grid sm:grid-cols-2 gap-2">
        {(["CA", "US"] as const).map((m) => (
          <MarketCard key={m} market={m} active={m === market} onClick={() => setMarket(m)} />
        ))}
      </div>
      {(paper.isLoading || analyses.isLoading) && <Skeleton />}
      <Failure error={paper.error ?? analyses.error ?? refresh.error} />
      {account && !analyses.isLoading && (
        <div key={market} className="space-y-4">
          <Notice label="Paper money">
            You choose the trades; nothing real is bought. Prices are real, each trade costs {account.cost_bps} bps<InfoTip text={TERMS.bps} />,
            and dividends go to cash. Each market has its own account in Canadian dollars{market === "US" && ", so US results include exchange-rate moves"}. One month of a few stocks is mostly luck, so one good month doesn&apos;t prove the ratings work.
          </Notice>
          <div className="flex items-center gap-3 text-xs text-muted-foreground">
            {account.as_of && <span>Prices as of {account.as_of}</span>}
            <div className="flex-1" />
            <button className={btnGhost} disabled={refresh.isPending} onClick={() => refresh.mutate(market)}>
              <RefreshCw className={`h-3 w-3 ${refresh.isPending ? "animate-spin" : ""}`} /> Refresh prices
            </button>
          </div>
          <Summary account={account} />
          {account.curve.length > 1 && <EquityChart points={account.curve} start={account.starting_cash} series={SERIES} />}
          <Waiting account={account} />
          <div className="space-y-2">
            <BlockHeading title="What you own" />
            <Positions account={account} rated={rated} onSelect={onSelect} />
          </div>
          <PickStocks account={account} rated={rated} onSelect={onSelect} />
          <Trades account={account} />
          <StartOver key={account.starting_cash} account={account} />
        </div>
      )}
    </div>
  );
}
