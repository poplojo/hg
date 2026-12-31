import json
import os
import warnings
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests

warnings.filterwarnings("ignore")

# ==============================================================================
# EXACT 60-MIN ORB STRATEGY (TARGET_1.5R) | POWERED BY TWELVE DATA (NO YAHOO!)
# ==============================================================================
MARKETS = {
    "QQQ": {"name": "Nasdaq 100 (QQQ / US100)", "cost_bps": 0.00018},
    "SPY": {"name": "S&P 500 (SPY / US500)",    "cost_bps": 0.00014},
}

INITIAL_CAPITAL = 100000.0
RISK_PER_TRADE = 0.0050        # 0.50% ($500 on $100k)
DAILY_STOP_PCT = 0.0150        # Auto-stop for the day at -1.5%
MAX_LEVERAGE = 4.0
REWARD_TO_RISK = 1.5           # Exact winning TARGET_1.5R rule

ORB_START = "09:30"
ORB_END = "10:25"              # Last 5m bar of 9:30-10:30 AM ET window
ENTRY_CUTOFF = "13:55"         # Last 5m bar that can trigger entry at 2:00 PM ET
FLATTEN_TIME = "15:55"         # Close everything by 3:55 PM ET ($0 overnight swap)

STATE_FILE = "live_state.json"
NY_TZ = ZoneInfo("America/New_York")

TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY", "")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


def notify(msg: str):
    print(msg)
    if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:
        try:
            requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={"chat_id": TELEGRAM_CHAT_ID, "text": msg},
                timeout=10,
            )
        except Exception as e:
            print(f"[Telegram skipped: {e}]")


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {
        "equity": INITIAL_CAPITAL,
        "peak_equity": INITIAL_CAPITAL,
        "max_dd_pct": 0.0,
        "total_costs": 0.0,
        "day": None,
        "day_start_eq": INITIAL_CAPITAL,
        "locked_today": False,
        "orb": {},
        "traded_today": [],
        "open_pos": {},
        "trades": [],
        "eod_sent_day": None,
    }


def save_state(state: dict):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def fetch_5m(sym: str) -> pd.DataFrame:
    if not TWELVEDATA_API_KEY:
        print(f"[{sym}] ERROR: TWELVEDATA_API_KEY secret is missing!")
        return pd.DataFrame()

    try:
        resp = requests.get(
            "https://api.twelvedata.com/time_series",
            params={
                "symbol": sym,
                "interval": "5min",
                "outputsize": 150,
                "timezone": "America/New_York",
                "apikey": TWELVEDATA_API_KEY,
            },
            timeout=15,
        )
        data = resp.json()
    except Exception as e:
        print(f"[{sym}] Request error: {e}")
        return pd.DataFrame()

    if "values" not in data:
        print(f"[{sym}] API error: {data}")
        return pd.DataFrame()

    df = pd.DataFrame(data["values"])
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_localize(
        NY_TZ, ambiguous="NaT", nonexistent="shift_forward"
    )
    df = df.dropna(subset=["datetime"]).set_index("datetime")
    df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close"})
    for col in ("Open", "High", "Low", "Close"):
        df[col] = df[col].astype(float)
    df = df[["Open", "High", "Low", "Close"]]
    df = df[(df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0) & (df["Close"] > 0)]
    return df[~df.index.duplicated(keep="first")].sort_index()


def close_position(state: dict, sym: str, exit_px: float, exit_time: str, reason: str):
    pos = state["open_pos"][sym]
    cost = pos["notional"] * MARKETS[sym]["cost_bps"]
    raw_ret = ((exit_px - pos["entry"]) / pos["entry"]) * pos["dir"]
    net_pnl = (raw_ret * pos["notional"]) - cost

    state["equity"] += net_pnl
    state["total_costs"] += cost
    state["peak_equity"] = max(state["peak_equity"], state["equity"])
    dd = ((state["peak_equity"] - state["equity"]) / state["peak_equity"]) * 100.0
    state["max_dd_pct"] = max(state["max_dd_pct"], dd)

    r_mult = net_pnl / max(pos["risk_usd"], 1.0)
    trade = {
        "date": state["day"],
        "symbol": sym,
        "dir": "LONG" if pos["dir"] == 1 else "SHORT",
        "entry_time": pos["entry_time"],
        "exit_time": exit_time,
        "entry": round(pos["entry"], 2),
        "exit": round(exit_px, 2),
        "pnl": round(net_pnl, 2),
        "r": round(r_mult, 2),
        "reason": reason,
        "equity_after": round(state["equity"], 2),
    }
    state["trades"].append(trade)
    del state["open_pos"][sym]

    tag = "WIN" if net_pnl > 0 else "LOSS"
    notify(
        f"[{tag} - {reason}] {MARKETS[sym]['name']} {trade['dir']}\n"
        f"Entry: {trade['entry']} -> Exit: {trade['exit']}\n"
        f"PnL: ${net_pnl:+,.2f} ({r_mult:+.2f}R) | Balance: ${state['equity']:,.2f}"
    )


def main():
    now_et = datetime.now(NY_TZ)
    today_str = now_et.strftime("%Y-%m-%d")
    time_et_str = now_et.strftime("%H:%M")

    print(f"=== ORB Live Paper Check | {today_str} {time_et_str} ET ===")
    if now_et.weekday() >= 5:
        print("Weekend — market closed.")
        return

    state = load_state()

    if state["day"] != today_str:
        state["day"] = today_str
        state["day_start_eq"] = state["equity"]
        state["locked_today"] = False
        state["orb"] = {}
        state["traded_today"] = []
        state["open_pos"] = {}

    closed_cutoff = pd.Timestamp(now_et).floor("5min") - pd.Timedelta(minutes=5)
    latest_dfs = {}

    for sym, info in MARKETS.items():
        df = fetch_5m(sym)
        if len(df) == 0:
            continue
        latest_dfs[sym] = df

        today_df = df[df.index.date == now_et.date()]
        if len(today_df) == 0:
            print(f"[{sym}] No bars yet today (latest bar: {df.index[-1]}).")
            continue

        closed_df = today_df[today_df.index <= closed_cutoff]
        if len(closed_df) == 0:
            continue

        # 1. Build 9:30-10:30 AM ET Opening Range once ready
        if sym not in state["orb"] and time_et_str >= "10:30":
            orb_bars = closed_df.between_time(ORB_START, ORB_END)
            if len(orb_bars) >= 8:
                hi = float(orb_bars["High"].max())
                lo = float(orb_bars["Low"].min())
                rng = hi - lo
                if rng > 0 and (rng / hi) >= 0.0010:
                    mid = 0.5 * (hi + lo)
                    state["orb"][sym] = {"high": hi, "low": lo, "range": rng, "mid": mid}
                    notify(
                        f"[BOX SET] {info['name']}\n"
                        f"High: {hi:.2f} | Low: {lo:.2f} | Stop (Mid): {mid:.2f}"
                    )
                else:
                    state["traded_today"].append(sym)
                    print(f"[{sym}] Range too small ({rng:.2f}) — skipping today.")

        # 2. Check for first clean 5m breakout close after 10:30 AM ET
        if (
            not state["locked_today"]
            and sym in state["orb"]
            and sym not in state["traded_today"]
            and sym not in state["open_pos"]
        ):
            levels = state["orb"][sym]
            post_bars = closed_df.between_time("10:30", ENTRY_CUTOFF)
            for idx_pos in range(len(post_bars)):
                b_ts = post_bars.index[idx_pos]
                b_close = float(post_bars["Close"].iloc[idx_pos])
                sig = 1 if b_close > levels["high"] else (-1 if b_close < levels["low"] else 0)
                if sig != 0:
                    next_bars = today_df[today_df.index > b_ts]
                    if len(next_bars) == 0:
                        break
                    ent_ts = next_bars.index[0]
                    ent_px = float(next_bars["Open"].iloc[0])
                    sl_px = levels["mid"]
                    sl_dist = abs(ent_px - sl_px)
                    stop_pct = max(sl_dist / ent_px, 0.0010)
                    risk_usd = state["equity"] * RISK_PER_TRADE
                    notional = min(risk_usd / stop_pct, state["equity"] * MAX_LEVERAGE)
                    actual_risk = notional * stop_pct
                    tp_px = ent_px + sig * (REWARD_TO_RISK * sl_dist)

                    state["open_pos"][sym] = {
                        "dir": sig,
                        "entry_time": str(ent_ts),
                        "entry": ent_px,
                        "sl": sl_px,
                        "tp": tp_px,
                        "notional": notional,
                        "risk_usd": actual_risk,
                        "last_checked": str(b_ts),
                    }
                    state["traded_today"].append(sym)
                    side = "LONG" if sig == 1 else "SHORT"
                    notify(
                        f"[ENTER {side}] {info['name']}\n"
                        f"Time: {ent_ts.strftime('%H:%M ET')} | Entry: {ent_px:.2f}\n"
                        f"SL (Mid): {sl_px:.2f} | TP (1.5R): {tp_px:.2f} | Risk: ${actual_risk:,.0f}"
                    )
                    break

        # 3. Manage open position across any completed bars since last check
        if sym in state["open_pos"]:
            pos = state["open_pos"][sym]
            last_ts = pd.Timestamp(pos["last_checked"])
            new_bars = closed_df[closed_df.index > last_ts]
            for b_ts, row in new_bars.iterrows():
                if sym not in state["open_pos"]:
                    break
                h, l, c = float(row["High"]), float(row["Low"]), float(row["Close"])
                d = pos["dir"]
                t_str = b_ts.strftime("%H:%M")

                hit_sl = (l <= pos["sl"]) if d == 1 else (h >= pos["sl"])
                hit_tp = (h >= pos["tp"]) if d == 1 else (l <= pos["tp"])
                hit_eod = (t_str >= FLATTEN_TIME)

                if hit_sl:
                    close_position(state, sym, pos["sl"], str(b_ts), "SL")
                elif hit_tp:
                    close_position(state, sym, pos["tp"], str(b_ts), "TP")
                elif hit_eod:
                    close_position(state, sym, c, str(b_ts), "EOD")
                else:
                    pos["last_checked"] = str(b_ts)

            if sym in state["open_pos"] and time_et_str >= FLATTEN_TIME:
                last_c = float(today_df["Close"].iloc[-1])
                close_position(state, sym, last_c, str(today_df.index[-1]), "EOD")

    # 4. Daily safety brake (-1.5%)
    unrealized = 0.0
    for sym, pos in state["open_pos"].items():
        if sym in latest_dfs:
            px_now = float(latest_dfs[sym]["Close"].iloc[-1])
            unrealized += ((px_now - pos["entry"]) / pos["entry"]) * pos["dir"] * pos["notional"]
    mtm = state["equity"] + unrealized
    if not state["locked_today"] and ((mtm - state["day_start_eq"]) / INITIAL_CAPITAL) <= -DAILY_STOP_PCT:
        for sym in list(state["open_pos"].keys()):
            px_flat = float(latest_dfs[sym]["Close"].iloc[-1]) if sym in latest_dfs else state["open_pos"][sym]["entry"]
            close_position(state, sym, px_flat, str(now_et), "DAILY_STOP")
        state["locked_today"] = True
        notify(f"[DAILY STOP HIT] Trading locked until tomorrow. Balance: ${state['equity']:,.2f}")

    # 5. End-of-Day summary
    if time_et_str >= "15:58" and state["eod_sent_day"] != today_str and state["day"] == today_str:
        day_pnl = state["equity"] - state["day_start_eq"]
        total_pnl = state["equity"] - INITIAL_CAPITAL
        wins = sum(1 for t in state["trades"] if t["pnl"] > 0)
        tot = len(state["trades"])
        wr = (wins / tot * 100.0) if tot else 0.0
        state["eod_sent_day"] = today_str
        notify(
            f"[END OF DAY - {today_str}]\n"
            f"Today PnL: ${day_pnl:+,.2f}\n"
            f"Total PnL: ${total_pnl:+,.2f} ({(total_pnl/INITIAL_CAPITAL)*100:+.2f}%)\n"
            f"Balance: ${state['equity']:,.2f} | Max DD: -{state['max_dd_pct']:.2f}%\n"
            f"Trades: {tot} | Win Rate: {wr:.1f}%"
        )

    save_state(state)
    print(f"Saved {STATE_FILE} | Balance: ${state['equity']:,.2f} | Open: {list(state['open_pos'].keys())}")


if __name__ == "__main__":
    main()
