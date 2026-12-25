import type { Forecast } from "../api";
import { TERMS } from "../glossary";
import { BlockHeading, changeColor, signed } from "./shared";

const CASES = [
  { key: "bull", label: "Good case" },
  { key: "base", label: "Middle case" },
  { key: "bear", label: "Bad case" },
] as const;

// Scores at the rating cutoffs of 0.15 and 0.30 standard deviations.
const BANDS = [
  { label: "Sell", to: 38, className: "bg-red-500/50" },
  { label: "Underweight", to: 44, className: "bg-orange-400/50" },
  { label: "Hold", to: 56, className: "bg-yellow-400/50" },
  { label: "Overweight", to: 62, className: "bg-emerald-400/50" },
  { label: "Buy", to: 100, className: "bg-green-500/50" },
];

// Scores bunch around 50, so the scale zooms in on the part they use.
const SCALE = { from: 20, to: 80 };
const position = (score: number) =>
  ((Math.min(Math.max(score, SCALE.from), SCALE.to) - SCALE.from) / (SCALE.to - SCALE.from)) * 100;

function verdict(score: number, peer: string) {
  if (Math.abs(score - 50) <= 2) return `Forecast to do about as well as ${peer}.`;
  const size = Math.abs(score - 50) < 6 ? "slightly " : "";
  return `Forecast to do ${size}${score > 50 ? "better" : "worse"} than ${peer}.`;
}

function Scale({ score }: { score: number }) {
  return (
    <div className="relative pt-3" aria-hidden>
      <div className="absolute top-0 -translate-x-1/2 text-[10px] leading-none" style={{ left: `${position(score)}%` }}>▼</div>
      <div className="flex gap-px">
        {BANDS.map((b, i) => (
          <div key={b.label} style={{ width: `${position(b.to) - position(BANDS[i - 1]?.to ?? 0)}%` }} className="min-w-0">
            <div className={`h-2 ${b.className}`} />
            <div className="mt-1 text-[10px] text-muted-foreground truncate text-center">{b.label}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

export function ScoreBox({ score, forecast, factors }: {
  score: number;
  forecast: Forecast;
  factors: { factor: string; effect: string }[];
}) {
  const months = Math.round(forecast.horizon_days / 21);
  const center = forecast.center_pct ?? 0;
  const total = CASES.reduce((sum, c) => sum + forecast.scenarios[c.key].p, 0) || 1;
  return (
    <div className="space-y-2">
      <BlockHeading title="Why this score" help={TERMS.score} />
      <div className="border border-border px-4 py-3 space-y-4">
        <div className="flex items-baseline gap-3 flex-wrap">
          <span className="text-2xl font-mono tabular-nums">{Math.round(score)}</span>
          <span className="text-xs text-muted-foreground">out of 100</span>
          <span className="text-sm">{verdict(score, center ? "your average rated stock" : `the index (${forecast.benchmark})`)}</span>
        </div>
        <Scale score={score} />

        <div className="grid gap-4 lg:grid-cols-2">
          <div className="space-y-2 min-w-0">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-left text-muted-foreground">
                  <th className="py-1 font-medium">Next {months} months</th>
                  <th className="py-1 font-medium text-right">Vs index</th>
                  <th className="py-1 font-medium text-right">Chance</th>
                  <th className="py-1 font-medium text-right">Adds</th>
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums">
                {CASES.map(({ key, label }) => {
                  const { p, excess_pct } = forecast.scenarios[key];
                  return (
                    <tr key={key} className="border-t border-border">
                      <td className="py-1 font-sans">{label}</td>
                      <td className={`py-1 text-right ${changeColor(excess_pct)}`}>{signed(excess_pct)}</td>
                      <td className="py-1 text-right">{Math.round((p / total) * 100)}%</td>
                      <td className="py-1 text-right">{signed((p / total) * excess_pct)}</td>
                    </tr>
                  );
                })}
                <tr className="border-t border-border font-medium">
                  <td className="py-1 font-sans" colSpan={3}>Average forecast</td>
                  <td className="py-1 text-right">{signed(forecast.expected_pct)}</td>
                </tr>
                {center !== 0 && (
                  <>
                    <tr className="border-t border-border">
                      <td className="py-1 font-sans" colSpan={3}>Average across rated stocks</td>
                      <td className="py-1 text-right">{signed(center)}</td>
                    </tr>
                    <tr className="border-t border-border font-medium">
                      <td className="py-1 font-sans" colSpan={3}>Better or worse than average</td>
                      <td className="py-1 text-right">{signed(forecast.expected_pct - center)}</td>
                    </tr>
                  </>
                )}
              </tbody>
            </table>
            <p className="text-xs text-muted-foreground">
              This stock normally moves about ±{forecast.volatility_pct.toFixed(0)}% against the index in {months} months
              {forecast.volatility_estimated && " (a default, as it has too little price history)"}. The score weighs the
              {center ? " gap to the average stock" : " average forecast"} against that, so the same forecast moves a calm stock&apos;s score more than a jumpy one&apos;s.
            </p>
          </div>

          {factors.length > 0 && (
            <div className="min-w-0">
              <div className="py-1 text-xs font-medium text-muted-foreground">What the AI weighed</div>
              <ul className="text-xs">
                {factors.map((f, i) => (
                  <li key={i} className="border-t border-border py-1">
                    <span className="font-medium">{f.factor}</span>
                    <span className="text-muted-foreground"> · {f.effect}</span>
                  </li>
                ))}
              </ul>
              <p className="pt-2 text-xs text-muted-foreground">
                The AI&apos;s own claims, with no fixed weights. Evidence is in the decision below; check it before acting.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
