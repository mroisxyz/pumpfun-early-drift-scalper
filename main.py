"""Early-drift scalper for the pump.fun paper sprint.

Measured on the published dev window: a long entry taken at a random moment
loses money on average, and the least bad zone is a young curve whose real
reserves are still small (the first minutes of a coin's life carry positive
drift), while chasing coins that already hold tens of SOL of real reserves is
the worst. So this bot only trades early curves, takes them while buyers are
still in control and the price sits near its recent high, and leaves each
position quickly: a trailing stop once it is in profit, a hard stop, or a
maximum holding age. A position that runs far past its cost widens its trail so
a completing curve can pay out.

Signals per coin over a sliding window of slots:
  momentum = price now / price at the window's start - 1
  flow     = signed quote volume traded inside the window
  buy share  = share of the last ten trades that were buys
Entry requires momentum >= ENTRY_MOMENTUM, flow >= ENTRY_FLOW, at least
MIN_TRADES in the window, a buy share of at least MIN_BUY_SHARE, a trade in the
last MAX_IDLE slots, and real reserves under MAX_RQ SOL. Candidates are ranked
by momentum * flow.

Exits are decided on what the position would actually pay if sold now (curve,
protocol and creator fees deducted) against its recorded cost:
  - trailing stop: value fell TRAIL below the best value seen since entry,
    once it is ARM above cost (RUNNER_TRAIL once it is RUNNER above)
  - hard stop: value fell STOP below cost
  - maximum holding age
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL
BPS = 10_000

LOOKBACK = 60            # slots in the signal window
MIN_TRADES = 3           # trades needed in the window before a coin can be entered
ENTRY_MOMENTUM = 0.03     # price up at least 3% over the window
ENTRY_FLOW = 20_000_000  # at least 0.02 SOL of net buying in the window
MIN_BUY_SHARE = 0.5
MAX_IDLE = 30            # slots without a trade: the coin is asleep
MAX_RQ = 5 * SOL         # only early curves
TRAIL = 0.40
ARM = 0.05
RUNNER = 1.5
RUNNER_TRAIL = 0.40
STOP = 0.20
MAX_AGE = 600            # slots
STAKE_FRAC = 0.08        # of cash per position
MIN_STAKE = 10_000_000  # 0.01 SOL: the round-trip guardrail's floor
MAX_STAKE = 2 * SOL
SLIP_BUY = 800
SLIP_SELL = BPS


class History:
    """Sliding window of (slot, price, signed_quote) per mint."""

    __slots__ = ("points",)

    def __init__(self):
        self.points = deque()

    def add(self, slot, price, quote):
        self.points.append((slot, price, quote))

    def prune(self, slot):
        cutoff = slot - LOOKBACK
        while self.points and self.points[0][0] < cutoff:
            self.points.popleft()

    def momentum(self):
        if len(self.points) < 2:
            return 0.0
        first = self.points[0][1]
        last = self.points[-1][1]
        if first <= 0:
            return 0.0
        return last / first - 1.0

    def flow(self):
        return sum(p[2] for p in self.points)

    def buy_share(self):
        recent = list(self.points)[-10:]
        if not recent:
            return 0.0
        return sum(1 for p in recent if p[2] > 0) / len(recent)

    def last_slot(self):
        return self.points[-1][0] if self.points else 0

    def trades(self):
        return len(self.points)


class Position:
    __slots__ = ("cost", "peak", "slot")

    def __init__(self, cost, slot):
        self.cost = cost
        self.peak = cost
        self.slot = slot


history = {}
positions = {}
sent = {}


def spot(curve):
    if curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def proceeds(tokens, curve, hello):
    """What selling `tokens` now would pay: curve output minus protocol and creator fees."""
    t = int(tokens)
    vq = curve.virtual_quote_reserves
    vt = curve.virtual_token_reserves
    if t <= 0 or vt <= 0:
        return 0
    q = t * vq // (vt + t)
    fee = (q * hello["fees"]["protocol_bps_fallback"] + BPS - 1) // BPS
    creator = (q * hello["fees"]["creator_bps_fallback"] + BPS - 1) // BPS
    return q - fee - creator


def on_batch(state, batch):
    slot = batch["slot"]
    hello = state.hello
    tx = state.tx_fee_lamports()
    max_pos = hello["caps"]["max_open_positions"]
    max_orders = hello["caps"]["max_orders_per_batch"]

    # 1. Fills: book a buy's position, drop a sell's.
    for f in batch["fills"]:
        tag = sent.pop(f["client_id"], None)
        mint = f["mint"]
        if f["status"] != "filled":
            continue
        if f["side"] == "buy" and tag == "b":
            cost = int(f["quote_lamports"]) + tx
            pos = positions.get(mint)
            if pos is None:
                positions[mint] = Position(cost, f["slot"])
            else:
                pos.cost += cost
        elif f["side"] == "sell" and tag == "s":
            positions.pop(mint, None)

    # 2. Market data.
    for e in batch["events"]:
        mint = e["mint"]
        curve = state.curves.get(mint)
        if curve is None or e["event"] != "TradeEvent":
            continue
        h = history.get(mint)
        if h is None:
            h = history[mint] = History()
        quote = int(e["quote_amount"])
        h.add(e["slot"], spot(curve), quote if e["is_buy"] else -quote)
    for h in history.values():
        h.prune(slot)

    # A position the harness already closed (curve completed) is gone from the account.
    for mint in list(positions):
        if mint not in state.positions:
            positions.pop(mint, None)

    # 3. Exits.
    orders = []
    selling = set()
    for mint, pos in sorted(positions.items()):
        held = state.positions.get(mint)
        curve = state.curves.get(mint)
        if held is None or curve is None:
            continue
        if any(p.order["side"] == "sell" and p.order["mint"] == mint for p in state.pending.values()):
            continue
        value = proceeds(held.token_amount, curve, hello)
        if value > pos.peak:
            pos.peak = value
        trail = RUNNER_TRAIL if value > pos.cost * (1 + RUNNER) else TRAIL
        age = slot - pos.slot
        if (
            value < pos.cost * (1.0 - STOP)
            or (pos.peak > pos.cost * (1 + ARM) and value < pos.peak * (1 - trail))
            or age > MAX_AGE
            or curve.complete
        ):
            cid = state.client_id()
            sent[cid] = "s"
            selling.add(mint)
            orders.append({"side": "sell", "client_id": cid, "mint": mint,
                           "token_amount": held.token_amount, "max_slippage_bps": SLIP_SELL})

    # 4. Entries, best candidate first.
    pending_buys = {p.order["mint"] for p in state.pending.values() if p.order["side"] == "buy"}
    free_slots = max_pos - state.committed_position_count()
    cands = []
    for mint, h in history.items():
        if mint in positions or mint in pending_buys or mint in selling:
            continue
        if h.trades() < MIN_TRADES:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        if curve.real_quote_reserves > MAX_RQ:
            continue
        if slot - h.last_slot() > MAX_IDLE:
            continue
        mom = h.momentum()
        if mom < ENTRY_MOMENTUM:
            continue
        flow = h.flow()
        if flow < ENTRY_FLOW or h.buy_share() < MIN_BUY_SHARE:
            continue
        cands.append((mom * flow, mint))
    cands.sort(reverse=True)

    cash = state.free_cash_lamports()
    for _, mint in cands:
        if free_slots <= 0 or len(orders) >= max_orders:
            break
        cap = state.max_buy_lamports(mint)
        stake = int(state.cash * STAKE_FRAC)
        stake = max(MIN_STAKE, min(stake, MAX_STAKE, cap))
        if stake > cap or stake < MIN_STAKE or cash < stake + tx:
            continue
        cid = state.client_id()
        sent[cid] = "b"
        orders.append({"side": "buy", "client_id": cid, "mint": mint,
                       "quote_lamports": stake, "max_slippage_bps": SLIP_BUY})
        cash -= stake + tx
        free_slots -= 1
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
