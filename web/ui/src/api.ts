export type Rating = "BUY" | "OVERWEIGHT" | "HOLD" | "UNDERWEIGHT" | "SELL" | "UNKNOWN";

export interface Quote {
  market_cap: number | null;
  price: number | null;
  change_pct: number | null;
  currency: string | null;
}

export interface UniverseStock extends Quote {
  ticker: string;
  company: string;
  sector: string;
  rank: number;
  // Added by the user, not part of the index.
  custom?: boolean;
}

export type StockMarket = "CA" | "US";
export type StockIndex = "tsx60" | "nasdaq100" | "sp100";

export interface Universe {
  name: string;
  fetched_at: number;
  stocks: UniverseStock[];
}

export interface PhaseTiming {
  key: string;
  label: string;
  seconds: number;
}

export interface Tokens {
  input: number;
  output: number;
  calls: number;
  // Only providers that report it (claude-cli); list price, not a charge there.
  cost_usd?: number;
}

export interface ModelOption {
  value: string;
  label: string;
}

export interface Provider {
  key: string;
  label: string;
  available: boolean;
  deep: ModelOption[];
  quick: ModelOption[];
}

export interface Models {
  providers: Provider[];
  default: { provider: string; deep: string; quick: string };
}

export type ReportKey =
  | "market" | "sentiment" | "news" | "fundamentals"
  | "bull" | "bear" | "research_manager" | "trader"
  | "aggressive" | "conservative" | "neutral" | "final" | "value";

export interface Forecast {
  expected_pct: number;
  scenarios: Record<"bull" | "base" | "bear", { p: number; excess_pct: number }>;
  benchmark: string;
  horizon_days: number;
  volatility_pct: number;
  volatility_estimated: boolean;
  // Recent average forecast, subtracted before rating; 0 when there were too few to average.
  center_pct?: number;
}

export interface AnalysisSummary {
  ticker: string;
  company: string | null;
  trade_date: string;
  rating: Rating;
  // Long-term owner's view; absent on analyses made before it existed.
  value_rating?: Rating | null;
  // Absent on analyses made before ratings were computed from forecasts.
  forecast?: Forecast | null;
  // 0-100, 50 = level with the average forecast; null without a forecast.
  score?: number | null;
  // 1 = highest score; null when there is no recent forecast to compare.
  forecast_rank?: number | null;
  run_id: string;
  created_at: number;
  duration_s: number;
  model: { provider: string; deep: string; quick: string; analyst?: string };
  quote: Quote;
  tokens?: Tokens;
  timings?: PhaseTiming[];
  reused?: { fundamentals?: string };
  warnings: string[];
  history: { trade_date: string; rating: Rating | null }[];
}

export interface Analysis extends Omit<AnalysisSummary, "history"> {
  reports: Record<ReportKey, string>;
  factors?: { factor: string; effect: string }[];
  dates: string[];
}

export type ItemStatus = "queued" | "running" | "done" | "failed" | "cancelled" | "interrupted";

export interface RunItem {
  ticker: string;
  company: string | null;
  status: ItemStatus;
  stage: string | null;
  stages_done: number;
  rating?: Rating;
  tokens?: Tokens;
  cached?: boolean;
  error?: string;
  started_at?: number;
  finished_at?: number;
}

export interface Run {
  id: string;
  created_at: number;
  trade_date: string;
  status: "queued" | "running" | "done" | "failed" | "cancelled" | "interrupted";
  quick: boolean;
  force?: boolean;
  reuse_fundamentals?: boolean;
  error?: string;
  cancel_requested?: boolean;
  config: { llm_provider: string; deep_think_llm: string; quick_think_llm: string };
  items: RunItem[];
  stages: { key: string; label: string }[];
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `${res.status} ${res.statusText}`);
  }
  return res.json();
}

export interface WatchSettings {
  enabled: boolean;
  auto: boolean;
  interval_min: number;
  move_pct: number;
  max_reruns_per_day: number;
  quick: boolean;
}

export interface WatchLevel {
  above: number | null;
  below: number | null;
}

export interface WatchEvent {
  id: string;
  ticker: string;
  at: number;
  price: number;
  base_price: number;
  base_date: string;
  reason: string;
  prev_rating: Rating;
  new_rating: Rating | null;
  status: "triggered" | "waiting" | "running" | "done" | "failed" | "skipped";
  error?: string;
  seen: boolean;
}

export interface Watch {
  settings: WatchSettings;
  levels: Record<string, WatchLevel>;
  prices: Record<string, { price: number; at: number; base: number }>;
  events: WatchEvent[];
  unseen: number;
  last_check?: number;
  market_open: boolean;
  suggestions: Record<string, { price: number; side: "above" | "below"; label: string }[]>;
}

export interface ChartPoint {
  date: string;
  close: number;
  volume: number | null;
  sma20: number | null;
  sma50: number | null;
  rsi: number | null;
  macd: number | null;
  signal: number | null;
  hist: number | null;
}

export interface MarketEvent {
  date: string;
  days: number;
  kind: "earnings" | "dividend";
  label: string;
  detail: string;
}

export interface Market {
  points: ChartPoint[];
  summary: Partial<Record<
    "change_1w" | "change_1m" | "change_3m" | "change_1y" | "high_52w" | "low_52w" |
    "rsi" | "macd" | "signal" | "sma20" | "sma50" | "sma200", number | null>>;
  events: MarketEvent[];
}

export type SimSource = "forward" | "backtest";

export interface SimStats {
  n_obs: number;
  total_return: number;
  max_drawdown: number;
  sharpe?: number;
  psr?: number;
  dsr?: number | null;
  verdict: string;
  reasons: string[];
}

export interface SimSide {
  final_equity: number;
  pnl: number;
  dividends: number;
  costs: number;
  stats: SimStats;
}

export interface SimHolding {
  ticker: string;
  rating: Rating;
  rating_date: string;
  shares: number;
  price: number | null;
  value: number;
}

export interface SimTrade {
  date: string;
  ticker: string;
  rating: Rating;
  side: "BUY" | "SELL";
  shares: number;
  price: number;
  cost: number;
}

export interface EquityPoint {
  date: string;
  strategy: number;
  benchmark?: number;
}

export type ScoreHorizon = "1m" | "3m";

export interface ScoreSummary {
  scored: number;
  waiting: number;
  forecasts_scored: number;
  rank_correlation: number | null;
  by_rating: Partial<Record<Rating, { count: number; avg_excess_pct: number }>>;
}

export interface Scorecard {
  summary: Record<"forecast" | "earlier", Record<ScoreHorizon, ScoreSummary>>;
}

export type RankMethod = "forecast" | "calm" | "momentum_3m" | "momentum_12m";

export interface RuleScores {
  ratings: number;
  dates: number;
  scores: Record<RankMethod, number | null>;
}

export interface Simulation {
  error?: string;
  generated: string;
  settings: { starting_cash: number; rating_weights: Record<string, number>; cost_bps: number; universe_size: number };
  tickers: string[];
  strategy: SimSide;
  benchmark: SimSide | null;
  excess: SimStats | null;
  matched: { pnl: number; stats: SimStats } | null;
  picking: SimStats | null;
  scorecard: Scorecard;
  rules: Record<ScoreHorizon, RuleScores>;
  holdings: SimHolding[];
  cash: number;
  trades: SimTrade[];
  pending: { ticker: string; date: string; rating: Rating }[];
  skipped: { ticker: string; date: string; rating: string; reason: string }[];
  equity_curve: EquityPoint[];
}

export interface ScheduleSettings {
  enabled: boolean;
  weekday: number;
  hour: number;
  quick: boolean;
  tickers: string[];
}

export interface Schedule {
  settings: ScheduleSettings;
  next_due: string;
  tickers_now: string[];
  last_week?: string;
  last_run_id?: string;
}

export interface PaperPosition {
  ticker: string;
  company: string | null;
  shares: number;
  // Not already waiting to be sold.
  available: number;
  avg_cost: number;
  price: number;
  value: number;
  pnl: number;
  pnl_pct: number;
  dividends: number;
  bought_rating: Rating | null;
  bought_on: string;
}

export interface PaperPending {
  id: string;
  ticker: string;
  side: "BUY" | "SELL";
  amount: number | null;
  shares: number | null;
}

export interface PaperTrade {
  id: string;
  date: string;
  ticker: string;
  side: "BUY" | "SELL";
  shares: number;
  price: number;
  cost: number;
  gain: number | null;
  rating?: Rating | null;
}

export interface PaperPoint {
  date: string;
  account: number;
  index: number;
}

// All money is CAD.
export interface PaperAccount {
  market: StockMarket;
  starting_cash: number;
  cost_bps: number;
  equity: number;
  pnl: number;
  index_pnl: number;
  cash: number;
  reserved: number;
  available_cash: number;
  realized: number;
  dividends: number;
  costs: number;
  positions: PaperPosition[];
  pending: PaperPending[];
  trades: PaperTrade[];
  skipped: { id: string; ticker: string; side: string; date: string; reason: string }[];
  curve: PaperPoint[];
  as_of: string | null;
  // Profit fields stay null until the month is up.
  review: { started: string; due: string; pnl: number | null; index_pnl: number | null } | null;
}

export type PaperOrder = { ticker: string } & ({ side: "BUY"; amount: number } | { side: "SELL"; shares: number });

const put = (body: unknown) => ({ method: "PUT", body: JSON.stringify(body) });

export const api = {
  universe: (index: StockIndex, refresh = false) =>
    request<Universe>(`/api/universe?index=${index}${refresh ? "&refresh=true" : ""}`),
  sectors: () => request<Record<string, string>>("/api/sectors"),
  addTicker: (symbol: string, market: StockMarket, index: StockIndex) =>
    request<{ ticker: string; added: boolean; universe: Universe }>("/api/universe/tickers", {
      method: "POST",
      body: JSON.stringify({ symbol, market, index }),
    }),
  removeTicker: (ticker: string, index: StockIndex) =>
    request<Universe>(`/api/universe/tickers/${encodeURIComponent(ticker)}?index=${index}`, { method: "DELETE" }),
  analyses: () => request<{ analyses: AnalysisSummary[] }>("/api/analyses"),
  analysis: (ticker: string, date?: string) =>
    request<Analysis>(`/api/analyses/${encodeURIComponent(ticker)}${date ? `?date=${date}` : ""}`),
  market: (ticker: string) => request<Market>(`/api/market/${encodeURIComponent(ticker)}`),
  runs: () => request<{ runs: Run[] }>("/api/runs"),
  models: () => request<Models>("/api/models"),
  createRun: (body: {
    tickers: { ticker: string; company?: string }[];
    trade_date?: string;
    quick: boolean;
    provider: string;
    deep_model: string;
    quick_model: string;
    force: boolean;
    reuse_fundamentals: boolean;
  }) =>
    request<Run>("/api/runs", { method: "POST", body: JSON.stringify(body) }),
  cancelRun: (id: string) => request<Run>(`/api/runs/${id}/cancel`, { method: "POST" }),
  watch: () => request<Watch>("/api/watch"),
  watchSettings: (body: Partial<WatchSettings>) => request<WatchSettings>("/api/watch/settings", put(body)),
  watchLevels: (ticker: string, body: WatchLevel) =>
    request<Watch>(`/api/watch/levels/${encodeURIComponent(ticker)}`, put(body)),
  watchSeen: (eventId?: string) =>
    request<{ ok: boolean }>(`/api/watch/seen${eventId ? `?event_id=${eventId}` : ""}`, { method: "POST" }),
  watchRerun: (eventId: string) => request<WatchEvent>(`/api/watch/events/${eventId}/rerun`, { method: "POST" }),
  watchCheck: () => request<{ ok: boolean }>("/api/watch/check", { method: "POST" }),
  simulation: (source: SimSource, includeContaminated: boolean, refresh = false) =>
    request<Simulation>(`/api/simulation?source=${source}&include_contaminated=${includeContaminated}${refresh ? "&refresh=true" : ""}`),
  paper: (market: StockMarket, refresh = false) =>
    request<PaperAccount>(`/api/paper?market=${market}${refresh ? "&refresh=true" : ""}`),
  paperOrders: (market: StockMarket, orders: PaperOrder[]) =>
    request<PaperAccount>("/api/paper/orders", { method: "POST", body: JSON.stringify({ market, orders }) }),
  paperCancel: (market: StockMarket, id: string) =>
    request<PaperAccount>(`/api/paper/orders/${id}?market=${market}`, { method: "DELETE" }),
  paperReset: (market: StockMarket, starting_cash: number) =>
    request<PaperAccount>("/api/paper/reset", { method: "POST", body: JSON.stringify({ market, starting_cash }) }),
  schedule: () => request<Schedule>("/api/schedule"),
  scheduleSettings: (body: Partial<ScheduleSettings>) => request<Schedule>("/api/schedule/settings", put(body)),
  scheduleRun: () => request<Run>("/api/schedule/run", { method: "POST" }),
};

export const queryKeys = {
  universes: ["universe"] as const,
  universe: (index: StockIndex) => ["universe", index] as const,
  sectors: ["sectors"] as const,
  analyses: ["analyses"] as const,
  analysis: (ticker: string, date?: string) => ["analysis", ticker, date ?? "latest"] as const,
  market: (ticker: string) => ["market", ticker] as const,
  runs: ["runs"] as const,
  models: ["models"] as const,
  watch: ["watch"] as const,
  simulation: (source: SimSource, includeContaminated: boolean) => ["simulation", source, includeContaminated] as const,
  paper: (market: StockMarket) => ["paper", market] as const,
  schedule: ["schedule"] as const,
};
