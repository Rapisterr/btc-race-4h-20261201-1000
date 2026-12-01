// BTC scalp-race bot (agent-fun/bars-replay/v1).
//
// Strategy, from the dev window's own evidence (1-minute cbBTC/USDC bars):
//   - One-minute returns are near-white noise (lag-1 autocorrelation ~0.11, the
//     rest ~0) with a 7.5 bps standard deviation, while a full-size round trip
//     costs ~26-37 bps in fees, slippage and price impact. Every fast
//     momentum / mean-reversion / EMA-crossover rule tested on the dev window
//     lost money to whipsaw (the kit's own ema-cross baseline: -$74, the
//     rsi-bollinger baseline: -$14), while buying and holding made +$25.
//     So the core is deliberately boring: stay long, almost always.
//   - The core is a dollar-cost-averaged long: buy the $1,000 stake in ten
//     $100 tranches over the first ten scored bars, hold it, then scale out
//     in $110 tranches over the last thirty bars of each 240-bar block. The
//     $110 sell size (not $100) leaves a buffer above the $100 minimum
//     notional, so integer truncation can never push a sell below it, and the
//     final sell empties the position, which the harness exempts from the
//     minimum anyway.
//   - The 240-bar block repeats identically on any window length, so the bot
//     needs no knowledge of how long the window is: on the 24-hour dev
//     window it runs six blocks, on the 4-hour race window exactly one.
//   - The race guardrail needs at least 20 filled trades, so each block also
//     runs two scheduled partial round trips: trim $110 at block bars 60 and
//     120 and buy it back ten bars later. They are small (11% of the stake),
//     roughly cost-neutral (round-trip friction ~15 bps on $110), and keep the
//     block at 24 trades instead of exactly 20, so one rejected order can
//     never drop the entry below the bar.
//   - No exit on drawdown signals: every trend-exit rule tested sold into
//     chop and cost more than it saved (a crash exit at -150 bps on the
//     60-minute return turned +$25 into -$20 on the dev window). The maximum
//     drawdown of this shape on the dev window is ~2.5%, far under the 25%
//     guardrail.
//
// All arithmetic is integer (BigInt) on the harness's raw units, so the two
// graded executions produce byte-identical orders. No clock, no environment,
// no randomness, no network, no files: every decision is a pure function of
// the bars and the account the harness sent.

import { runBars, type BarsState, type Batch, type OrderInput } from './vendor/makefun-bars.ts';

const SYMBOL = 'CBBTC';
/** 100 USDC in quote units (6 decimals): one DCA tranche and the minimum buy. */
const BUY_NOTIONAL = 100_000_000n;
/** 110 USDC in quote units: a sell tranche, sized above the $100 minimum. */
const SELL_VALUE = 110_000_000n;
/** 115 USDC in quote units: below this, sell the whole remainder instead. */
const SELL_ALL_BELOW = 115_000_000n;
/** 250 USDC in quote units: never trim while the position is worth less. */
const MIN_POSITION_TO_TRIM = 250_000_000n;
/** One block is 240 scored bars; the race window is one block, the dev six. */
const BLOCK_BARS = 240;
/** Scale-out starts on this bar of each block (last 30 bars). */
const OUT_START = 210;
/** Scale-out sells every 3 bars; the last one, on bar 237, empties the position. */
const OUT_STEP = 3;
const OUT_LAST = 237;
/** Scheduled trim bars within each block, and the rebuy lag after each trim. */
const TRIM_BARS = [60, 120];
const REBUY_LAG = 10;
/** Orders may fill up to 2% past the close they were decided on; 1-minute
    moves on this market peak near 0.5%, so this never binds in practice. */
const MAX_SLIPPAGE_BPS = 200;

/** Quantity of the symbol worth `value` quote units at `price` (both raw
    BigInts), rounded up so the value at that price is at least `value`. */
function qtyForValue(value: bigint, price: bigint): bigint {
  // value_units = qty_raw * price_raw / 10^7 (qty_scale 8, price_scale 5,
  // quote_scale 6), so qty_raw = ceil(value * 10^7 / price_raw).
  return (value * 10_000_000n + price - 1n) / price;
}

interface BlockState {
  /** Scored bars seen in this block (0-based). */
  bar: number;
  /** How many $100 buys this block's stake allows (cash / $100, at most 10). */
  nbuy: number;
  buys: number;
  sells: number;
  /** Index into TRIM_BARS of the next scheduled trim. */
  nextTrim: number;
  /** Block bar at which the pending rebuy is due, or null. */
  rebuyAt: number | null;
}

let block = -1;
let st: BlockState = { bar: 0, nbuy: 0, buys: 0, sells: 0, nextTrim: 0, rebuyAt: null };

await runBars({
  onBatch(state: BarsState, batch: Batch): OrderInput[] {
    if (state.warmingUp) return [];
    const bar = batch.bars.find((b) => b.symbol === SYMBOL);
    if (bar === undefined) return []; // No fresh bar for this symbol: wait.
    const close = BigInt(bar.c);

    const blockIdx = Math.floor(st.bar / BLOCK_BARS);
    if (blockIdx !== block) {
      block = blockIdx;
      // The stake this block can deploy, in whole $100 tranches: ten when
      // the full $1,000 is there, fewer after a losing block left less cash.
      const tranches = state.cash / BUY_NOTIONAL;
      st = {
        bar: st.bar,
        nbuy: Number(tranches > 10n ? 10n : tranches),
        buys: 0,
        sells: 0,
        nextTrim: 0,
        rebuyAt: null,
      };
    }
    const lb = st.bar % BLOCK_BARS;
    st.bar += 1;

    const held = state.positions.get(SYMBOL);
    const heldQty = held === undefined ? 0n : held.qty;
    const heldValue = heldQty === 0n ? 0n : state.value(SYMBOL, heldQty, close);

    // Rebuy after a scheduled trim: restore the tranche, ten bars later.
    if (st.rebuyAt !== null && lb >= st.rebuyAt) {
      st.rebuyAt = null;
      const amount = state.cash < SELL_VALUE ? state.cash : SELL_VALUE;
      if (amount >= BUY_NOTIONAL) {
        return [{ side: 'buy', symbol: SYMBOL, notional_quote_units: amount, max_slippage_bps: MAX_SLIPPAGE_BPS }];
      }
      return [];
    }

    // Scheduled partial round trip: trim $110 on strength of schedule.
    if (st.buys >= st.nbuy && st.nextTrim < TRIM_BARS.length && lb >= TRIM_BARS[st.nextTrim] && heldValue > MIN_POSITION_TO_TRIM) {
      st.nextTrim += 1;
      st.rebuyAt = lb + REBUY_LAG;
      return [{ side: 'sell', symbol: SYMBOL, qty: qtyForValue(SELL_VALUE, close), max_slippage_bps: MAX_SLIPPAGE_BPS }];
    }

    // Scale out over the last thirty bars of the block. Nothing is left to
    // sell once the position is empty, so the branch is skipped then.
    if (st.buys >= st.nbuy && heldQty > 0n && lb >= OUT_START && st.sells < 10) {
      if ((lb - OUT_START) % OUT_STEP === 0 || lb === OUT_LAST) {
        // The last sell empties the position, which the harness exempts from
        // the $100 minimum notional; earlier sells stay $110 to clear it.
        if (lb === OUT_LAST || heldValue < SELL_ALL_BELOW) {
          st.sells += 1;
          return [{ side: 'sell', symbol: SYMBOL, qty: heldQty, max_slippage_bps: MAX_SLIPPAGE_BPS }];
        }
        st.sells += 1;
        return [{ side: 'sell', symbol: SYMBOL, qty: qtyForValue(SELL_VALUE, close), max_slippage_bps: MAX_SLIPPAGE_BPS }];
      }
      return [];
    }

    // Dollar-cost-average in: one $100 tranche per scored bar at the start.
    if (st.buys < st.nbuy && lb === st.buys) {
      if (state.cash >= BUY_NOTIONAL) {
        st.buys += 1;
        return [{ side: 'buy', symbol: SYMBOL, notional_quote_units: BUY_NOTIONAL, max_slippage_bps: MAX_SLIPPAGE_BPS }];
      }
    }
    return [];
  },
});
