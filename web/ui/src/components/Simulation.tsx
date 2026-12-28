import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CalendarClock, LineChart, Play, RefreshCw } from "lucide-react";
import {
  api, queryKeys,
  type EquityPoint, type RankMethod, type Rating, type Schedule, type Scorecard as Score, type SimSide, type SimSource, type SimStats, type Simulation as Sim,
} from "../api";
import { Legend, Panel, domainOf, useWidth, type Series } from "./Charts";
import {
  BlockHeading, EmptyState, InfoTip, Notice, RATING_LABELS, RatingBadge, Segmented, Skeleton, btn, btnGhost, changeColor,
} from "./shared";
import { RATING_SCALE, TERMS } from "../glossary";

const money = (v: number) => v.toLocaleString(undefined, { style: "currency", currency: "CAD", maximumFractionDigits: 0 });
const pct = (v: number) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(2)}%`;
const DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];

const SERIES: Series<EquityPoint>[] = [
  { key: "strategy", label: "Ratings strategy", className: "stroke-foreground" },
  { key: "benchmark", label: "Buy & hold all", className: "stroke-chart-1", dashed: true },
];

export function Stat({ label, help, value, sub, tone }: { label: string; help: string; value: string; sub?: string; tone?: string }) {
  return (
    <div className="border border-border px-3 py-2">
      <div className="inline-flex items-center text-[10px] font-mono uppercase tracking-widest text-muted-foreground">
        {label}<InfoTip text={help} />
      </div>
      <div className={`text-lg font-medium tabular-nums ${tone ?? ""}`}>{value}</div>
      {sub && <div className="text-[11px] text-muted-foreground tabular-nums">{sub}</div>}
    </div>
  );
}

export function EquityChart<P extends { date: string }>({ points, start, series }: { points: P[]; start: number; series: Series<P>[] }) {
  const [ref, width] = useWidth();
  const [hover, setHover] = useState<number | null>(null);
  const shown = points[hover ?? points.length - 1] ?? points[points.length - 1];
  const domain = domainOf(points, series.map((s) => s.key));
  // Early on the curve moves by less than $1k, where whole thousands would all read the same.
  const digits = domain[1] - domain[0] < 1_000 ? 2 : domain[1] - domain[0] < 10_000 ? 1 : 0;
  return (
    <div className="space-y-2">
      <div className="flex items-center gap-3 flex-wrap">
        <Legend series={series} />
        <div className="flex-1" />
        <span className="text-[11px] font-mono text-muted-foreground tabular-nums">
          {shown.date}
          {series.map((s) => shown[s.key] != null && ` · ${s.label} ${money(shown[s.key] as number)}`)}
        </span>
      </div>
      <div ref={ref}>
        {width > 0 && (
          <Panel points={points} width={width} height={220} series={series}
            domain={domain} guides={[start]}
            hover={hover} onHover={setHover} format={(v) => `${(v / 1000).toFixed(digits)}k`} showDates />
        )}
      </div>
      <p className="text-[11px] text-muted-foreground">Grey dashed line: starting cash ({money(start)}).</p>
    </div>
  );
}

function Summary({ sim }: { sim: Sim }) {
  const start = sim.settings.starting_cash;
  const side = (s: SimSide | null) => s ? `${money(s.pnl)} (${pct(s.pnl / start)})` : "—";
  const lead = sim.benchmark ? sim.strategy.pnl - sim.benchmark.pnl : null;
  const picked = sim.matched ? sim.strategy.pnl - sim.matched.pnl : null;
  return (
    <div className="grid grid-cols-2 md:grid-cols-5 gap-2">
      <Stat label="Paper equity" help={TERMS.paperEquity} value={money(sim.strategy.final_equity)} sub={`from ${money(start)}`} />
      <Stat label="Strategy P/L" help={`${TERMS.pnl} ${TERMS.drawdown}`} value={side(sim.strategy)} tone={changeColor(sim.strategy.pnl)}
        sub={`max drawdown ${(sim.strategy.stats.max_drawdown * 100).toFixed(1)}%`} />
      <Stat label="Buy & hold P/L" help={TERMS.buyHold} value={side(sim.benchmark)} tone={changeColor(sim.benchmark?.pnl ?? null)}
        sub={sim.benchmark ? `max drawdown ${(sim.benchmark.stats.max_drawdown * 100).toFixed(1)}%` : undefined} />
      <Stat label="Vs buy & hold" help={TERMS.vsBuyHold} value={lead == null ? "—" : money(lead)} tone={changeColor(lead)}
        sub={`${sim.strategy.stats.n_obs} trading days`} />
      <Stat label="Vs same cash" help={TERMS.vsMatched} value={picked == null ? "—" : money(picked)} tone={changeColor(picked)}
        sub={sim.matched ? `spread evenly: ${money(sim.matched.pnl)}` : undefined} />
    </div>
  );
}

function Verdict({ title, help, stats }: { title: string; help: string; stats: SimStats }) {
  return (
    <div className="space-y-2">
      <BlockHeading title={title} help={help}>
        <span className="text-xs font-medium uppercase">{stats.verdict}</span>
      </BlockHeading>
      <ul className="text-xs text-muted-foreground list-disc pl-5 space-y-0.5">
        {stats.reasons.map((r) => <li key={r}>{r}</li>)}
      </ul>
    </div>
  );
}

function Holdings({ sim }: { sim: Sim }) {
  return (
    <div className="border border-border overflow-x-auto">
      <table className="w-full text-xs">
        <thead className="text-[10px] font-mono uppercase tracking-widest text-muted-foreground">
          <tr className="border-b border-border">
            <th className="text-left px-3 py-2">Ticker</th>
            <th className="text-left px-3 py-2"><span className="inline-flex items-center">Rating<InfoTip text={RATING_SCALE} /></span></th>
            <th className="text-left px-3 py-2">Rated</th><th className="text-right px-3 py-2">Shares</th>
            <th className="text-right px-3 py-2"><span className="inline-flex items-center">Last close<InfoTip text={TERMS.lastClose} /></span></th><th className="text-right px-3 py-2">Value</th>
          </tr>
        </thead>
        <tbody className="tabular-nums">
          {sim.holdings.map((h) => (
            <tr key={h.ticker} className="border-t border-border first:border-t-0">
              <td className="px-3 py-1.5 font-mono font-medium">{h.ticker}</td>
              <td className="px-3 py-1.5"><RatingBadge rating={h.rating} /></td>
              <td className="px-3 py-1.5 font-mono">{h.rating_date}</td>
              <td className="px-3 py-1.5 text-right">{h.shares}</td>
              <td className="px-3 py-1.5 text-right">{h.price == null ? "—" : h.price.toFixed(2)}</td>
              <td className="px-3 py-1.5 text-right">{h.value ? money(h.value) : "—"}</td>
            </tr>
          ))}
          <tr className="border-t border-border text-muted-foreground">
            <td className="px-3 py-1.5" colSpan={5}>Cash</td>
            <td className="px-3 py-1.5 text-right">{money(sim.cash)}</td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}

function Fills({ sim }: { sim: Sim }) {
  const recent = [...sim.trades].reverse().slice(0, 20);
  if (!recent.length) return <p className="text-xs text-muted-foreground">No fills yet.</p>;
  return (
    <div className="border border-border overflow-x-auto">
      <table className="w-full text-xs tabular-nums">
        <tbody>
          {recent.map((t, i) => (
            <tr key={i} className="border-t border-border first:border-t-0">
              <td className="px-3 py-1.5 font-mono">{t.date}</td>
              <td className="px-3 py-1.5 font-mono font-medium">{t.ticker}</td>
              <td className="px-3 py-1.5"><RatingBadge rating={t.rating} /></td>
              <td className="px-3 py-1.5">{t.side === "BUY" ? "Bought" : "Sold"} {t.shares} @ {t.price.toFixed(2)}</td>
              <td className="px-3 py-1.5 text-right text-muted-foreground">cost {t.cost.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const SCORED: Rating[] = ["BUY", "OVERWEIGHT", "HOLD", "UNDERWEIGHT", "SELL"];

function ScoreTable({ title, group }: { title: string; group: Score["summary"]["forecast"] }) {
  const total = group["1m"].scored + group["1m"].waiting;
  if (!total) return null;
  const cell = (rating: Rating, horizon: "1m" | "3m") => {
    const hit = group[horizon].by_rating[rating];
    return (
      <td className={`px-3 py-1.5 text-right ${changeColor(hit?.avg_excess_pct ?? null)}`}>
        {hit ? `${pct(hit.avg_excess_pct / 100)} (${hit.count})` : "—"}
      </td>
    );
  };
  const rank = group["3m"].rank_correlation ?? group["1m"].rank_correlation;
  return (
    <div className="border border-border overflow-x-auto">
      <table className="w-full text-xs tabular-nums">
        <thead className="text-[10px] font-mono uppercase tracking-widest text-muted-foreground">
          <tr className="border-b border-border">
            <th className="text-left px-3 py-2">{title}</th>
            <th className="text-right px-3 py-2">1 month vs index</th>
            <th className="text-right px-3 py-2">3 months vs index</th>
          </tr>
        </thead>
        <tbody>
          {SCORED.map((r) => (
            <tr key={r} className="border-t border-border first:border-t-0">
              <td className="px-3 py-1.5"><RatingBadge rating={r} /></td>
              {cell(r, "1m")}
              {cell(r, "3m")}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="border-t border-border px-3 py-1.5 text-[11px] text-muted-foreground">
        {total} ratings; {group["1m"].waiting} still waiting for 1 month, {group["3m"].waiting} for 3 months.
        {rank != null && <> Rank correlation {rank.toFixed(2)}<InfoTip text={TERMS.rankCorrelation} /></>}
      </p>
    </div>
  );
}

const METHODS: { key: RankMethod; label: string; help?: string }[] = [
  { key: "forecast", label: "AI forecast" },
  { key: "calm", label: "Calmest stocks", help: TERMS.ruleCalm },
  { key: "momentum_3m", label: "3-month momentum", help: TERMS.ruleMomentum3m },
  { key: "momentum_12m", label: "12-month momentum", help: TERMS.ruleMomentum12m },
];
const FEW_DATES = 10;

function RulesTable({ rules }: { rules: Sim["rules"] }) {
  const { "1m": month, "3m": quarter } = rules;
  if (month.scores.forecast == null && quarter.scores.forecast == null) {
    return <p className="text-xs text-muted-foreground">Not enough finished forecasts to compare yet.</p>;
  }
  const cell = (score: number | null) => (
    <td className={`px-3 py-1.5 text-right ${changeColor(score)}`}>{score == null ? "—" : score.toFixed(2)}</td>
  );
  return (
    <div className="border border-border overflow-x-auto">
      <table className="w-full text-xs tabular-nums">
        <thead className="text-[10px] font-mono uppercase tracking-widest text-muted-foreground">
          <tr className="border-b border-border">
            <th className="text-left px-3 py-2">Ranked by</th>
            <th className="text-right px-3 py-2">1 month score</th>
            <th className="text-right px-3 py-2">3 month score</th>
          </tr>
        </thead>
        <tbody>
          {METHODS.map((m) => (
            <tr key={m.key} className={`border-t border-border first:border-t-0 ${m.key === "forecast" ? "font-medium" : ""}`}>
              <td className="px-3 py-1.5"><span className="inline-flex items-center">{m.label}{m.help && <InfoTip text={m.help} />}</span></td>
              {cell(month.scores[m.key])}
              {cell(quarter.scores[m.key])}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="border-t border-border px-3 py-1.5 text-[11px] text-muted-foreground">
        1 month: {month.ratings} ratings on {month.dates} dates. 3 months: {quarter.ratings} on {quarter.dates}.
        {Math.max(month.dates, quarter.dates) < FEW_DATES && " With so few dates, the differences can easily be luck."}
      </p>
    </div>
  );
}

function SchedulePanel() {
  const qc = useQueryClient();
  const schedule = useQuery({ queryKey: queryKeys.schedule, queryFn: api.schedule });
  const save = useMutation({
    mutationFn: api.scheduleSettings,
    onSuccess: (data: Schedule) => qc.setQueryData(queryKeys.schedule, data),
  });
  const runNow = useMutation({
    mutationFn: api.scheduleRun,
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: queryKeys.schedule });
      qc.invalidateQueries({ queryKey: queryKeys.runs });
    },
  });
  if (!schedule.data) return null;
  const { settings, next_due, tickers_now } = schedule.data;
  const due = new Date(next_due);
  return (
    <div className="border border-border px-3 py-2 space-y-2 text-xs">
      <div className="flex items-center gap-x-4 gap-y-2 flex-wrap">
        <CalendarClock className="h-4 w-4 text-muted-foreground" />
        <label className="flex items-center gap-1.5">
          <input type="checkbox" checked={settings.enabled} onChange={(e) => save.mutate({ enabled: e.target.checked })} />
          Re-rate weekly<InfoTip text={TERMS.weekly} />
        </label>
        <label className="flex items-center gap-1.5">
          on
          <select className="bg-background border border-border px-1 h-7" value={settings.weekday}
            onChange={(e) => save.mutate({ weekday: Number(e.target.value) })}>
            {DAYS.map((d, i) => <option key={d} value={i}>{d}</option>)}
          </select>
          at
          <select className="bg-background border border-border px-1 h-7" value={settings.hour}
            onChange={(e) => save.mutate({ hour: Number(e.target.value) })}>
            {Array.from({ length: 24 }, (_, h) => <option key={h} value={h}>{`${h}:00`}</option>)}
          </select>
          Toronto time
        </label>
        <label className="flex items-center gap-1.5">
          <input type="checkbox" checked={settings.quick} onChange={(e) => save.mutate({ quick: e.target.checked })} />
          Quick (skip risk debate)<InfoTip text={TERMS.quick} />
        </label>
        <div className="flex-1" />
        <button className={btn} disabled={runNow.isPending || !tickers_now.length} onClick={() => runNow.mutate()}>
          <Play className="h-3 w-3" /> Run now
        </button>
      </div>
      <p className="text-muted-foreground">
        {settings.enabled
          ? `Next: ${due.toLocaleString(undefined, { weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZone: "America/Toronto" })} Toronto time`
          : "Paused"}
        {" · "}{tickers_now.length} tickers ({tickers_now.join(", ") || "none rated yet"})
      </p>
      {(save.error || runNow.error) && (
        <p className="text-destructive">{((save.error || runNow.error) as Error).message}</p>
      )}
    </div>
  );
}

export function Simulation() {
  const qc = useQueryClient();
  const [source, setSource] = useState<SimSource>("forward");
  const [contaminated, setContaminated] = useState(false);
  const key = queryKeys.simulation(source, contaminated);
  const sim = useQuery({ queryKey: key, queryFn: () => api.simulation(source, contaminated) });
  const refresh = useMutation({
    mutationFn: () => api.simulation(source, contaminated, true),
    onSuccess: (data) => qc.setQueryData(key, data),
  });
  const data = sim.data;
  const verdict = data && !data.error ? data.excess ?? data.strategy.stats : null;

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-3 flex-wrap">
        <Segmented
          options={[{ key: "forward", label: "Forward (rated at the time)" }, { key: "backtest", label: "Backtest (past dates)" }]}
          value={source}
          onChange={setSource}
        />
        <InfoTip text={`${TERMS.forward} ${TERMS.backtest}`} />
        {source === "backtest" && (
          <label className="flex items-center gap-1.5 text-xs">
            <input type="checkbox" checked={contaminated} onChange={(e) => setContaminated(e.target.checked)} />
            Include dates the model may remember<InfoTip text={TERMS.contaminated} />
          </label>
        )}
        <div className="flex-1" />
        <button className={btnGhost} disabled={refresh.isPending || sim.isFetching} onClick={() => refresh.mutate()}>
          <RefreshCw className={`h-3 w-3 ${refresh.isPending ? "animate-spin" : ""}`} /> Refresh prices
        </button>
      </div>

      {source === "forward" && <SchedulePanel />}

      {sim.isLoading && <Skeleton />}
      {sim.error && <p className="text-xs text-destructive">{(sim.error as Error).message}</p>}
      {data?.error && <EmptyState icon={LineChart} message={data.error} />}

      {data && !data.error && verdict && (
        <>
          <Notice label="Paper money">
            {money(data.settings.starting_cash)} split across {data.settings.universe_size} tickers; each rating holds
            {" "}{SCORED.map((r) => `${RATING_LABELS[r]} ${Math.round((data.settings.rating_weights[r] ?? 0) * 100)}%`).join(", ")} of its slot<InfoTip text={TERMS.slot} />.
            Fills at the next open, {data.settings.cost_bps} bps<InfoTip text={TERMS.bps} /> per side, dividends to cash.
            {contaminated && " Includes dates the model may remember: treat this as an upper bound."}
          </Notice>
          <Summary sim={data} />
          {data.equity_curve.length > 1
            ? <EquityChart points={data.equity_curve} start={data.settings.starting_cash} series={SERIES} />
            : <p className="text-xs text-muted-foreground">The curve starts after the first fill.</p>}

          <Verdict title="Does it beat buy-and-hold?" help={TERMS.verdict} stats={verdict} />
          {data.picking && <Verdict title="Do the ratings pick better stocks?" help={TERMS.picking} stats={data.picking} />}

          <div className="space-y-2">
            <BlockHeading title="Were the ratings right?" help={TERMS.scorecard} />
            <ScoreTable title="Forecast ratings" group={data.scorecard.summary.forecast} />
            <ScoreTable title="Earlier ratings (no forecast)" group={data.scorecard.summary.earlier} />
          </div>

          <div className="space-y-2">
            <BlockHeading title="Does the AI beat simple rules?" help={TERMS.rules} />
            <RulesTable rules={data.rules} />
          </div>

          <div className="space-y-2">
            <BlockHeading title="Holdings" />
            <Holdings sim={data} />
            {data.pending.map((p) => (
              <p key={`${p.ticker}${p.date}`} className="text-xs text-muted-foreground">
                Pending<InfoTip text={TERMS.pending} />: {p.ticker} {p.rating} from {p.date} fills at the next open.
              </p>
            ))}
            {data.skipped.map((s) => (
              <p key={`${s.ticker}${s.date}`} className="text-xs text-muted-foreground">
                Not traded: {s.ticker} {s.rating} from {s.date} ({s.reason}).
              </p>
            ))}
          </div>

          <div className="space-y-2">
            <BlockHeading title="Recent fills" />
            <Fills sim={data} />
          </div>
        </>
      )}
    </div>
  );
}
