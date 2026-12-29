import type { Rating } from "./api";

export const RATING_HELP: Record<Rating, string> = {
  BUY: "Strongest positive call: forecast to do much better than your average rated stock, allowing for how much this one moves. The paper portfolio holds the full slot for this stock.",
  OVERWEIGHT: "Mildly positive: forecast to do somewhat better than your average rated stock. The paper portfolio holds 75% of the slot.",
  HOLD: "Neutral: forecast to do about as well as your average rated stock. The paper portfolio holds half the slot.",
  UNDERWEIGHT: "Mildly negative: forecast to do somewhat worse than your average rated stock. The paper portfolio holds a quarter of the slot.",
  SELL: "Strongest negative call: forecast to do much worse than your average rated stock. Get out, or don't buy. The paper portfolio sells it (0%).",
  UNKNOWN: "The agents' final decision couldn't be read as one of the five ratings.",
};

export const RATING_SCALE =
  "Five-step scale, most to least positive: Buy, Overweight, Hold, Underweight, Sell. " +
  "Overweight and Underweight are the milder versions of Buy and Sell. Hover a badge for details.";

export const TERMS = {
  myEquity: "What your pretend account is worth: cash plus your shares at the latest price, in Canadian dollars.",
  myIndex: "What you would have made putting the same money into the index fund at the same moments (XIU for Canadian stocks, SPY for US ones). If this is higher than your profit, picking stocks didn't pay off.",
  myCash: "Cash you can still spend. Money for buys that haven't traded yet is set aside.",
  myReview: "Your profit or loss exactly one month after your first trade. It stays fixed after that, even if you keep trading.",
  myFill: "While the market is open, orders trade at the latest price, which can be about 15 minutes old. Otherwise they trade at the next market open, so the price may differ from the one shown.",
  ratingChange: "The rating when you last bought, then the rating now. A drop is a reason to look again.",
  slot: "The paper money is split equally between the stocks rated so far; each stock's share is its slot. The rating decides how much of the slot is invested.",
  paperEquity: "What the pretend account is worth now: cash plus shares valued at the last closing price.",
  pnl: "Profit or loss: how much the account gained or lost compared with the starting cash.",
  drawdown: "Max drawdown: the biggest drop from a high point to a later low. It shows how painful the worst stretch was.",
  buyHold: "Buy & hold: the comparison. Keep equal money in every stock from its first rating on, whatever the rating says. It is always fully invested.",
  vsBuyHold: "Strategy profit minus buy & hold profit. Positive means trading on the ratings did better than doing nothing.",
  verdict: "A statistics check on whether the lead over buy & hold is likely skill or just luck. It needs at least 60 trading days before it can say the edge looks real.",
  vsMatched: "Strategy profit minus the profit from investing the same share of the account, spread evenly over the same stocks. Holding cash helps both equally, so a lead here comes from picking stocks.",
  picking: "The same luck-or-skill check, against the same amount invested evenly. This is the better test of the ratings: a strategy that mostly holds cash beats buy & hold whenever the market falls. A good result is also tested against the same ratings dealt to random stocks 200 times; if luck does as well too often, the verdict drops.",
  forward: "Forward: ratings made on the day itself, so the AI couldn't know what happened next. The honest test.",
  backtest: "Backtest: ratings made later for past dates. Faster to collect, but the AI may remember what actually happened.",
  contaminated: "Dates before the AI's training cutoff. It may already know how those stocks moved, so results there look better than they should.",
  bps: "Basis points: 1 bp = 0.01%. 10 bps per side means each buy or sell costs 0.1% of its value.",
  quick: "Skips the three risk analysts' debate: about half the time and cost, at the price of a slightly less careful rating.",
  weekly: "Re-rates every tracked stock once a week so the paper portfolio trades on fresh ratings. Runs only while this server is on.",
  score: "0 to 100, higher is better. 50 means forecast to match your average rated stock over the next 3 months. The AI tends to be too negative about every stock, so ratings compare stocks with each other instead of with the index. It adjusts for how much the stock normally moves. Roughly: Buy 62+, Overweight 56-62, Hold 44-56, Underweight 38-44, Sell below 38. It is the AI's opinion, not a proven chance of winning.",
  forecastRank: "Your rated stocks ordered by score; 1 is the highest. It only compares them with each other, so number 1 can still be forecast to trail the index. Forecasts more than 7 days older than the newest are left out.",
  scorecard: "How each rating worked out: the stock's return minus its index's return, dividends included, 21 trading days (1 month) and 63 trading days (3 months) after the first open once it was saved. Good ratings show Buy at the top and Sell at the bottom.",
  rankCorrelation: "Whether higher forecasts really did better. 1 is a perfect ordering, 0 is no better than chance, below 0 is backwards. Weekly ratings of the same stock overlap, so treat it as a rough guide.",
  rules: "The AI's forecasts against rules that only look at past prices, on the same stocks and dates. Each score says how well a method ordered the stocks rated on the same day: 1 is perfect, 0 is chance, below 0 is backwards. If a free rule scores as well, the AI isn't adding much.",
  ruleCalm: "Prefers the stocks whose price moved the least from day to day over the past 3 months.",
  ruleMomentum3m: "Prefers the stocks that rose the most over the past 3 months.",
  ruleMomentum12m: "Prefers the stocks that rose the most over the past 12 months, leaving out the latest month because it tends to reverse.",
  lastClose: "The stock's price at the end of the latest trading day.",
  pending: "Saved after the latest market open, so it trades at the next one.",
  sma: "Simple moving average: the average closing price over the last N trading days. Price above it suggests an uptrend, below a downtrend.",
  rsi: "Relative Strength Index (0-100): how strong recent gains are versus losses. Above 70 is often called overbought, below 30 oversold.",
  macd: "MACD: the gap between a fast and a slow moving average, showing momentum. Above its signal line leans bullish, below leans bearish.",
  signal: "A 9-day average of MACD. MACD crossing above it is a common buy signal, crossing below a sell signal.",
  histogram: "MACD minus its signal line. Green bars mean momentum is improving, red bars mean it is fading.",
  range52w: "The lowest and highest price over the past year, and where today's price sits between them.",
  longTerm: "A separate long-term view from a value-investor agent, judging the business and its price rather than the next few weeks.",
} as const;
