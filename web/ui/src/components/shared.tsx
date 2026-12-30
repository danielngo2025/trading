import { useState } from "react";
import { ArrowDown, ArrowUp, Info, type LucideIcon } from "lucide-react";
import type { ItemStatus, Rating, StockMarket } from "../api";
import { RATING_HELP } from "../glossary";

export const RATING_LABELS: Record<Rating, string> = {
  BUY: "Buy",
  OVERWEIGHT: "Overweight",
  HOLD: "Hold",
  UNDERWEIGHT: "Underweight",
  SELL: "Sell",
  UNKNOWN: "Unclear",
};

export const MARKET_NAME: Record<StockMarket, string> = { CA: "Canada", US: "United States" };

/** Yahoo marks TSX and TSXV tickers with a suffix; US ones have none. */
export const marketOf = (ticker: string): StockMarket => (/\.(TO|V)$/.test(ticker) ? "CA" : "US");

/** The chosen market, remembered in this browser under `key`. */
export function useMarket(key: string): [StockMarket, (next: StockMarket) => void] {
  const [market, setMarket] = useState<StockMarket>(() => {
    try {
      return localStorage.getItem(key) === "US" ? "US" : "CA";
    } catch {
      return "CA";
    }
  });
  const change = (next: StockMarket) => {
    setMarket(next);
    try {
      localStorage.setItem(key, next);
    } catch {
      /* private mode */
    }
  };
  return [market, change];
}

const RATING_CLASSES: Record<Rating, string> = {
  BUY: "bg-green-100 text-green-800 dark:bg-green-900/30 dark:text-green-300",
  OVERWEIGHT: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/30 dark:text-emerald-300",
  HOLD: "bg-yellow-100 text-yellow-800 dark:bg-yellow-900/30 dark:text-yellow-300",
  UNDERWEIGHT: "bg-orange-100 text-orange-800 dark:bg-orange-900/30 dark:text-orange-300",
  SELL: "bg-red-100 text-red-800 dark:bg-red-900/30 dark:text-red-300",
  UNKNOWN: "bg-muted text-muted-foreground",
};

const RATING_DOTS: Record<Rating, string> = {
  BUY: "bg-green-500",
  OVERWEIGHT: "bg-emerald-400",
  HOLD: "bg-yellow-400",
  UNDERWEIGHT: "bg-orange-400",
  SELL: "bg-red-500",
  UNKNOWN: "bg-muted-foreground/40",
};

const TIP_W = 256;

/** Hover/focus popover; fixed-positioned so scrolling tables don't clip it. */
export function Tip({ text, children, focusable = false }: { text: string; children: React.ReactNode; focusable?: boolean }) {
  const [pos, setPos] = useState<{ x: number; y: number; below: boolean } | null>(null);
  const show = (e: React.SyntheticEvent<HTMLElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const below = r.top < 140;
    const x = Math.min(Math.max(r.left + r.width / 2, TIP_W / 2 + 8), window.innerWidth - TIP_W / 2 - 8);
    setPos({ x, y: below ? r.bottom + 6 : r.top - 6, below });
  };
  const hide = () => setPos(null);
  return (
    <span className="inline-flex items-center cursor-help" tabIndex={focusable ? 0 : undefined}
      onMouseEnter={show} onMouseLeave={hide} onFocus={show} onBlur={hide}>
      {children}
      <span className="sr-only">{text}</span>
      {pos && (
        <span role="tooltip" aria-hidden style={{ left: pos.x, top: pos.y, width: TIP_W }}
          className={`fixed z-50 -translate-x-1/2 ${pos.below ? "" : "-translate-y-full"} pointer-events-none border border-border bg-popover text-popover-foreground px-2.5 py-1.5 text-[11px] leading-snug font-sans font-normal normal-case tracking-normal text-left whitespace-normal shadow-md`}>
          {text}
        </span>
      )}
    </span>
  );
}

/** Small (i) next to a term, explaining it on hover or keyboard focus. */
export function InfoTip({ text }: { text: string }) {
  return (
    <Tip text={text} focusable>
      <Info className="h-3 w-3 ml-1 text-muted-foreground/70 hover:text-foreground" aria-hidden />
    </Tip>
  );
}

export function RatingBadge({ rating }: { rating: Rating }) {
  return (
    <Tip text={RATING_HELP[rating]}>
      <span
        className={`inline-flex items-center px-1.5 py-0.5 text-[10px] font-medium whitespace-nowrap ${RATING_CLASSES[rating]}`}
      >
        {RATING_LABELS[rating]}
      </span>
    </Tip>
  );
}

/** Oldest → newest, so a drift from Hold to Sell reads left to right. */
export function RatingTrail({ history }: { history: { trade_date: string; rating: Rating | null }[] }) {
  return (
    <div className="flex items-center gap-1">
      {[...history].reverse().map((h) => (
        <span
          key={h.trade_date}
          title={`${h.trade_date}: ${RATING_LABELS[h.rating ?? "UNKNOWN"]}`}
          className={`h-2 w-2 rounded-full ${RATING_DOTS[h.rating ?? "UNKNOWN"]}`}
        />
      ))}
    </div>
  );
}

const STATUS_CLASSES: Record<ItemStatus, string> = {
  queued: "bg-muted text-muted-foreground",
  running: "bg-blue-100 text-blue-800 dark:bg-blue-900/30 dark:text-blue-300",
  done: "bg-green-100 text-green-800 dark:bg-green-900/30 dark:text-green-300",
  failed: "bg-red-100 text-red-800 dark:bg-red-900/30 dark:text-red-300",
  cancelled: "bg-muted text-muted-foreground",
  interrupted: "bg-orange-100 text-orange-800 dark:bg-orange-900/30 dark:text-orange-300",
};

export function StatusBadge({ status }: { status: ItemStatus }) {
  return (
    <span
      className={`inline-flex items-center px-1.5 py-0.5 text-[10px] font-medium capitalize whitespace-nowrap ${STATUS_CLASSES[status]}`}
    >
      {status}
    </span>
  );
}

export function price(value: number | null, currency?: string | null): string {
  if (value == null) return "—";
  return `$${value.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}${
    currency && currency !== "CAD" ? ` ${currency}` : ""
  }`;
}

export function marketCap(value: number | null, currency?: string | null): string {
  if (value == null) return "—";
  const unit = currency && currency !== "CAD" ? ` ${currency}` : "";
  if (value >= 1e12) return `$${(value / 1e12).toFixed(2)}T${unit}`;
  if (value >= 1e9) return `$${(value / 1e9).toFixed(1)}B${unit}`;
  return `$${(value / 1e6).toFixed(0)}M${unit}`;
}

export function signed(value: number | null, digits = 1): string {
  if (value == null) return "—";
  return `${value > 0 ? "+" : ""}${value.toFixed(digits)}%`;
}

export function changeColor(value: number | null): string {
  if (value == null || value === 0) return "text-muted-foreground";
  return value > 0 ? "text-green-600 dark:text-green-500" : "text-destructive";
}

export function daysSince(isoDate: string): number {
  return Math.floor((Date.now() - new Date(`${isoDate}T00:00:00`).getTime()) / 86_400_000);
}

export function duration(seconds: number): string {
  if (seconds < 60) return `${seconds}s`;
  const m = Math.floor(seconds / 60);
  return m < 60 ? `${m}m ${seconds % 60}s` : `${Math.floor(m / 60)}h ${m % 60}m`;
}

export function tokens(t: { input: number; output: number } | undefined | null): string {
  if (!t) return "—";
  const total = t.input + t.output;
  if (total === 0) return "0";
  return total >= 1e6 ? `${(total / 1e6).toFixed(2)}M` : `${Math.round(total / 1000)}k`;
}

export function cost(usd: number | undefined | null): string {
  if (usd == null) return "";
  return usd < 0.01 && usd > 0 ? " · <$0.01" : ` · $${usd.toFixed(2)}`;
}

export const RATING_ORDER: Record<Rating, number> = { BUY: 0, OVERWEIGHT: 1, HOLD: 2, UNDERWEIGHT: 3, SELL: 4, UNKNOWN: 5 };

export interface Sort<K extends string> {
  key: K;
  desc: boolean;
}

/** Same column flips direction; a new one starts biggest-first unless it reads better the other way. */
export function nextSort<K extends string>(prev: Sort<K>, key: K, ascendingFirst: K[]): Sort<K> {
  return prev.key === key ? { key, desc: !prev.desc } : { key, desc: !ascendingFirst.includes(key) };
}

/** Missing values always sink to the bottom, whichever the direction. */
export function sortRows<T>(
  rows: T[],
  value: (row: T) => string | number | null | undefined,
  desc: boolean,
  tieBreak: (a: T, b: T) => number,
): T[] {
  return [...rows].sort((a, b) => {
    const x = value(a);
    const y = value(b);
    const noX = x == null || x === "";
    const noY = y == null || y === "";
    if (noX || noY) return Number(noX) - Number(noY) || tieBreak(a, b);
    const cmp = typeof x === "string" ? x.localeCompare(y as string) : x - (y as number);
    return (desc ? -cmp : cmp) || tieBreak(a, b);
  });
}

export function SortHeader<K extends string>({ label, col, sort, onSort, className, title, help }: {
  label: string;
  col: K;
  sort: Sort<K>;
  onSort: (key: K) => void;
  className: string;
  title?: string;
  help?: string;
}) {
  const active = sort.key === col;
  const Arrow = sort.desc ? ArrowDown : ArrowUp;
  return (
    <th className={className} title={title} aria-sort={active ? (sort.desc ? "descending" : "ascending") : "none"}>
      <span className="inline-flex items-center">
        <button
          type="button"
          onClick={() => onSort(col)}
          className={`inline-flex items-center gap-1 uppercase tracking-widest hover:text-foreground ${active ? "text-foreground" : ""}`}
        >
          {label}
          {active && <Arrow className="h-3 w-3" />}
        </button>
        {help && <InfoTip text={help} />}
      </span>
    </th>
  );
}

export function SectorSelect({ sectors, value, onChange }: { sectors: string[]; value: string; onChange: (sector: string) => void }) {
  return (
    <select
      aria-label="Sector"
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className="h-8 px-2 text-xs border border-border bg-background focus:outline-none focus:ring-1 focus:ring-ring"
    >
      <option value="all">All sectors</option>
      {sectors.map((s) => (
        <option key={s} value={s}>{s}</option>
      ))}
    </select>
  );
}

export function BlockHeading({ title, help, children }: { title: string; help?: string; children?: React.ReactNode }) {
  return (
    <div className="flex items-center gap-3 flex-wrap">
      <h4 className="inline-flex items-center text-[11px] font-mono uppercase tracking-widest text-muted-foreground font-medium">
        {title}
        {help && <InfoTip text={help} />}
      </h4>
      <div className="flex-1" />
      {children}
    </div>
  );
}

export function Notice({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-start gap-3 border border-border bg-muted px-3 py-2 text-xs">
      <span className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground shrink-0 pt-0.5">
        {label}
      </span>
      <span>{children}</span>
    </div>
  );
}

export function EmptyState({ icon: Icon, message }: { icon: LucideIcon; message: string }) {
  return (
    <div className="flex flex-col items-center justify-center py-16 text-center">
      <div className="bg-muted/50 p-4 mb-4">
        <Icon className="h-10 w-10 text-muted-foreground/50" />
      </div>
      <p className="text-sm text-muted-foreground">{message}</p>
    </div>
  );
}

export function Skeleton() {
  return (
    <div className="space-y-2 animate-pulse">
      {Array.from({ length: 6 }, (_, i) => (
        <div key={i} className="h-9 bg-muted" />
      ))}
    </div>
  );
}

export function Segmented<T extends string>({
  options,
  value,
  onChange,
}: {
  options: { key: T; label: string }[];
  value: T;
  onChange: (next: T) => void;
}) {
  return (
    <div className="flex items-center gap-1 border border-border rounded-md p-0.5 flex-wrap">
      {options.map((o) => (
        <button
          key={o.key}
          onClick={() => onChange(o.key)}
          className={`px-2 py-1 text-xs rounded transition-colors ${
            value === o.key
              ? "bg-accent text-foreground font-medium"
              : "text-muted-foreground hover:text-foreground hover:bg-accent/50"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** Line-variant tabs, matching nexio-per's PageTabBar. */
export function TabBar<T extends string>({
  items,
  value,
  onChange,
}: {
  items: { value: T; label: React.ReactNode }[];
  value: T;
  onChange: (next: T) => void;
}) {
  return (
    <div className="flex items-center gap-1 h-9 border-b border-border">
      {items.map((item) => (
        <button
          key={item.value}
          onClick={() => onChange(item.value)}
          className={`relative inline-flex h-full items-center gap-1.5 px-2 text-sm font-medium whitespace-nowrap transition-colors ${
            value === item.value
              ? "text-foreground after:absolute after:inset-x-0 after:-bottom-px after:h-0.5 after:bg-foreground"
              : "text-foreground/60 hover:text-foreground dark:text-muted-foreground dark:hover:text-foreground"
          }`}
        >
          {item.label}
        </button>
      ))}
    </div>
  );
}

export const btn =
  "inline-flex items-center gap-1.5 px-3 h-8 text-xs font-medium border border-border transition-colors disabled:opacity-50 disabled:pointer-events-none";
export const btnPrimary = `${btn} bg-primary text-primary-foreground border-primary hover:opacity-90`;
export const btnGhost = `${btn} hover:bg-accent`;
