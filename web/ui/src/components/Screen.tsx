import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, ListFilter, TrendingUp } from "lucide-react";
import { api, queryKeys, type AnalysisSummary, type Rating, type StockMarket } from "../api";
import {
  EmptyState,
  Notice,
  RATING_ORDER,
  RatingBadge,
  RatingTrail,
  SectorSelect,
  Segmented,
  Skeleton,
  SortHeader,
  changeColor,
  daysSince,
  duration,
  nextSort,
  price,
  signed,
  sortRows,
  Tip,
  type Sort,
} from "./shared";
import { RATING_SCALE, TERMS } from "../glossary";

type Filter = Rating | "all";

const FILTERS: { key: Filter; label: string }[] = [
  { key: "all", label: "All" },
  { key: "BUY", label: "Buy" },
  { key: "OVERWEIGHT", label: "Overweight" },
  { key: "HOLD", label: "Hold" },
  { key: "UNDERWEIGHT", label: "Underweight" },
  { key: "SELL", label: "Sell" },
];

type SortKey = "ticker" | "sector" | "rating" | "score" | "price" | "change_pct" | "trade_date";
type ScreenRow = AnalysisSummary & { sector: string };
// Columns that read naturally from the smallest value; for ratings that is Buy.
const ASCENDING_FIRST: SortKey[] = ["ticker", "sector", "rating"];

const SORT_VALUE: Record<SortKey, (a: ScreenRow) => string | number | null | undefined> = {
  ticker: (a) => a.ticker,
  sector: (a) => a.sector,
  rating: (a) => RATING_ORDER[a.rating],
  score: (a) => a.score,
  price: (a) => a.quote.price,
  change_pct: (a) => a.quote.change_pct,
  trade_date: (a) => a.trade_date,
};

const MARKET_KEY = "ta.screenMarket";
const MARKET_NAME: Record<StockMarket, string> = { CA: "Canada", US: "United States" };

/** Yahoo marks TSX and TSXV tickers with a suffix; US ones have none. */
const marketOf = (ticker: string): StockMarket => (/\.(TO|V)$/.test(ticker) ? "CA" : "US");

function loadMarket(): StockMarket {
  try {
    return localStorage.getItem(MARKET_KEY) === "US" ? "US" : "CA";
  } catch {
    return "CA";
  }
}

// Analyses older than this describe a market that has moved on.
const STALE_DAYS = 7;

function Row({ a, onSelect }: { a: ScreenRow; onSelect: (ticker: string) => void }) {
  const age = daysSince(a.trade_date);
  return (
    <tr
      onClick={() => onSelect(a.ticker)}
      className="border-t border-border hover:bg-accent/30 transition-colors cursor-pointer"
    >
      <td className="px-3 py-2">
        <div className="font-mono text-sm font-medium">{a.ticker}</div>
        <div className="text-[11px] text-muted-foreground truncate max-w-[160px]" title={a.company ?? undefined}>{a.company ?? "—"}</div>
      </td>
      <td className="px-3 py-2 text-[11px] text-muted-foreground hidden lg:table-cell">{a.sector || "—"}</td>
      <td className="px-3 py-2">
        <div className="flex items-center gap-1.5">
          <RatingBadge rating={a.rating} />
          {a.value_rating && (
            <span className="inline-flex items-center gap-1">
              <Tip text={TERMS.longTerm}><span className="text-[10px] font-mono text-muted-foreground">LT</span></Tip>
              <RatingBadge rating={a.value_rating} />
            </span>
          )}
          {a.warnings.length > 0 && (
            <span title={`Data gaps:\n${a.warnings.join("\n")}`} className="text-destructive inline-flex">
              <AlertTriangle className="h-3.5 w-3.5" />
            </span>
          )}
        </div>
      </td>
      <td className="px-3 py-2 text-xs font-mono tabular-nums">{a.score == null ? "—" : Math.round(a.score)}</td>
      <td className="px-3 py-2 hidden md:table-cell">
        <RatingTrail history={a.history} />
      </td>
      <td className="px-3 py-2 text-xs font-mono tabular-nums hidden sm:table-cell">
        {price(a.quote.price, a.quote.currency)}
      </td>
      <td className={`px-3 py-2 text-xs font-mono tabular-nums hidden sm:table-cell ${changeColor(a.quote.change_pct)}`}>
        {signed(a.quote.change_pct)}
      </td>
      <td className="px-3 py-2 text-xs font-mono tabular-nums whitespace-nowrap">
        <span className={age > STALE_DAYS ? "text-destructive" : ""} title={age > STALE_DAYS ? "Stale — re-run before acting" : undefined}>
          {a.trade_date}
        </span>
        <span className="text-[10px] text-muted-foreground ml-1.5">{age === 0 ? "today" : `${age}d`}</span>
      </td>
      <td className="px-3 py-2 text-xs font-mono tabular-nums text-muted-foreground whitespace-nowrap hidden lg:table-cell">
        {duration(a.duration_s)}
      </td>
      <td className="px-3 py-2 text-[11px] text-muted-foreground hidden xl:table-cell truncate max-w-[160px]">
        {a.model.deep}
      </td>
    </tr>
  );
}

export function Screen({ onSelect }: { onSelect: (ticker: string) => void }) {
  const [filter, setFilter] = useState<Filter>("all");
  const { data, isLoading } = useQuery({ queryKey: queryKeys.analyses, queryFn: api.analyses });
  const [sector, setSector] = useState("all");
  const [market, setMarket] = useState(loadMarket);
  const changeMarket = (next: StockMarket) => {
    setMarket(next);
    setSector("all"); // the other market may not have this sector
    try {
      localStorage.setItem(MARKET_KEY, next);
    } catch {
      /* private mode */
    }
  };
  const [sort, setSort] = useState<Sort<SortKey>>({ key: "rating", desc: false });
  // Ratings don't store a sector; the Run lists have it.
  const sectorOf = useQuery({ queryKey: queryKeys.sectors, queryFn: api.sectors }).data;
  const rated = data?.analyses ?? [];
  const all = useMemo<ScreenRow[]>(
    () =>
      (data?.analyses ?? [])
        .filter((a) => marketOf(a.ticker) === market)
        .map((a) => ({ ...a, sector: sectorOf?.[a.ticker] ?? "" })),
    [data, sectorOf, market],
  );
  const sectors = useMemo(() => [...new Set(all.map((a) => a.sector).filter(Boolean))].sort(), [all]);

  if (isLoading) return <Skeleton />;

  if (rated.length === 0) {
    return <EmptyState icon={TrendingUp} message="No analyses yet. Pick stocks under Run to start one." />;
  }

  const rows = sortRows(
    all.filter((a) => (filter === "all" || a.rating === filter) && (sector === "all" || a.sector === sector)),
    SORT_VALUE[sort.key],
    sort.desc,
    (x, y) => (y.score ?? -1) - (x.score ?? -1) || x.ticker.localeCompare(y.ticker),
  );
  const markets = (["CA", "US"] as const).map((key) => ({
    key,
    label: `${MARKET_NAME[key]} (${rated.filter((a) => marketOf(a.ticker) === key).length})`,
  }));
  const onSort = (key: SortKey) => setSort((prev) => nextSort(prev, key, ASCENDING_FIRST));
  const stale = all.filter((a) => daysSince(a.trade_date) > STALE_DAYS).length;
  const gaps = all.filter((a) => a.warnings.length > 0).length;

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-center gap-2 flex-wrap">
          <Segmented options={markets} value={market} onChange={changeMarket} />
          <Segmented options={FILTERS} value={filter} onChange={setFilter} />
          <SectorSelect sectors={sectors} value={sector} onChange={setSector} />
        </div>
        <div className="text-xs text-muted-foreground flex items-center gap-1.5">
          <ListFilter className="h-3.5 w-3.5" />
          {rows.length} of {all.length} shown
          {stale > 0 && <span className="text-destructive">· {stale} older than {STALE_DAYS} days</span>}
          {gaps > 0 && <span className="text-destructive">· {gaps} with data gaps</span>}
        </div>
      </div>

      <Notice label="Not advice">
        Each rating is one LLM&apos;s opinion after a scripted debate. It can misread numbers or rely on stale
        news. Open a ticker and read the bear case and the risk debate before you put money behind a Buy.
      </Notice>

      <div className="border border-border overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-accent/20 text-[10px] font-mono uppercase tracking-widest text-muted-foreground">
              <SortHeader label="Ticker" col="ticker" sort={sort} onSort={onSort} className="px-3 py-2 text-left font-medium" />
              <SortHeader label="Sector" col="sector" sort={sort} onSort={onSort} className="px-3 py-2 text-left font-medium hidden lg:table-cell" />
              <SortHeader label="Rating" col="rating" sort={sort} onSort={onSort} help={RATING_SCALE} className="px-3 py-2 text-left font-medium" />
              <SortHeader label="Score" col="score" sort={sort} onSort={onSort} help={TERMS.score} className="px-3 py-2 text-left font-medium" />
              <th className="px-3 py-2 text-left font-medium hidden md:table-cell">Trend</th>
              <SortHeader label="Price" col="price" sort={sort} onSort={onSort} className="px-3 py-2 text-left font-medium hidden sm:table-cell" />
              <SortHeader label="Day" col="change_pct" sort={sort} onSort={onSort} className="px-3 py-2 text-left font-medium hidden sm:table-cell" />
              <SortHeader label="As of" col="trade_date" sort={sort} onSort={onSort} className="px-3 py-2 text-left font-medium" />
              <th className="px-3 py-2 text-left font-medium hidden lg:table-cell">Took</th>
              <th className="px-3 py-2 text-left font-medium hidden xl:table-cell">Model</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((a) => (
              <Row key={a.ticker} a={a} onSelect={onSelect} />
            ))}
            {rows.length === 0 && (
              <tr className="border-t border-border">
                <td colSpan={10} className="px-3 py-8 text-center text-xs text-muted-foreground">
                  {all.length === 0
                    ? `No rated stocks in ${market === "US" ? "the United States" : "Canada"} yet. Pick some under Run.`
                    : "No rated stocks match these filters."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
