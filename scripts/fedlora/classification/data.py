"""Generate disjoint source, client-training, and held-out incident reports."""

from dataclasses import dataclass

import numpy as np

LABELS = ("Market data", "Exchange connectivity", "Order handling", "Reconciliation")
SOURCE = (
    ("price feed stopped", "market quotes went stale", "snapshot is missing", "ticker values froze",
     "price updates are delayed", "book sequence has a gap", "quote stream repeated a packet", "old bid and ask"),
    ("network session disconnected", "connection refused", "gateway login timed out", "heartbeat is missing",
     "exchange socket closed", "link dropped during logon", "connection reset by venue", "network route down"),
    ("order was rejected", "cancel request failed", "trade order stayed pending", "order message was invalid",
     "order did not execute", "price limit blocked submission", "cancel acknowledgement missing", "order size invalid"),
    ("account balances disagree", "settlement totals differ", "trade report discrepancy", "ledger totals do not match",
     "end of day records missing", "bookkeeping comparison failed", "trade records unmatched", "position balances differ"),
)
TARGET = (
    ("BBO multicast sequence gap", "stale NBBO quote feed", "L2 book crossed after snapshot",
     "ITCH replay has a packet gap", "BBO quote book stopped advancing", "market snapshot shows stale bid and ask"),
    ("FIX logon handshake timed out", "OUCH session lost heartbeat", "TCP reset on venue gateway",
     "peer disconnected during session logon", "missing FIX heartbeat after reconnect", "venue uplink is down"),
    ("IOC order rejected with invalid lot size", "cancel replace request stuck pending", "order ack missing for amend",
     "venue rejected order on tick size", "cancel ack failed after replace request", "order throttled on submission"),
    ("unmatched clearing allocation in blotter", "EOD ledger position break", "settlement cash totals disagree",
     "clearing blotter and ledger do not match", "unbalanced give-up allocation", "position break in end of day settlement"),
)
HOLDOUT_SIGNALS = (
    ("multicast book replay missed an ITCH packet", "BBO bid and ask went stale after the L2 snapshot",
     "NBBO feed shows a sequence gap", "quote stream stopped updating on the crossed book",
     "replayed market packets left the snapshot stale", "a gap in ITCH multicast delayed the new quotes"),
    ("FIX session disconnected while waiting for logon", "OUCH heartbeat failed on the venue uplink",
     "venue refused the TCP logon handshake", "reconnecting the gateway produces another TCP reset",
     "logon succeeded but the session lost its heartbeat", "venue peer is no longer accepting connections"),
    ("IOC submission failed the tick size check", "replace order still pending without an ack",
     "invalid lot rejected the order on submission", "amend ack arrived after the cancel timed out",
     "venue throttled a burst of IOC orders", "cancel replace rejected an invalid size"),
    ("blotter cash differs from the settlement ledger", "EOD clearing balances show an allocation break",
     "unmatched give-up shows up in the blotter", "the ledger position disagrees with clearing totals",
     "end of day settlement shows a position discrepancy", "clearing allocation did not reconcile with the ledger"),
)
SOURCE_FRAMES = ("Alert {}", "Ticket reports {}", "Team saw {}", "Check found {}", "Operator noted {}")
TRAIN_FRAMES = (
    "Ops flagged {} during the morning rotation", "During routine checks we observed {}",
    "Escalating {} from the primary desk", "Shift lead recorded {} in the incident queue",
    "Immediately investigate {} from the monitor", "Support has reported {} again",
    "Please route {} to the owning team", "Desk triage encountered {} during handoff",
)
TRAIN_CONTEXTS = ("primary monitor", "secondary monitor", "daily check")
HOLDOUT_FRAMES = (
    "Could someone investigate {} before the next shift", "We reproduced {} after restarting the service",
    "Follow-up confirms {} on today's monitor", "Unexpectedly seeing {} since the last deployment",
    "Our latest check still shows {}", "Handoff notes mention {} for a second time",
)


@dataclass(frozen=True)
class Device:
    id: str
    name: str
    context: str
    labels: tuple[int, ...]
    examples: int
    rank: int
    steps: int
    delay: float

    def describe(self) -> dict:
        return {
            "id": self.id, "name": self.name, "labels": [LABELS[label] for label in self.labels],
            "examples": self.examples, "rank": self.rank, "steps": self.steps,
        }


DEVICES = (
    Device("market-data", "Market Data Desk", "market open", (0, 1), 192, 8, 12, 0.25),
    Device("trading-gateway", "Trading Gateway", "venue beta", (1, 2), 128, 4, 9, 0.50),
    Device("post-trade", "Post-Trade Ops", "batch window", (2, 3), 64, 2, 6, 0.75),
)
Row = tuple[str, int]


def source_data() -> list[Row]:
    return [(frame.format(signal), label) for label, signals in enumerate(SOURCE)
            for signal in signals for frame in SOURCE_FRAMES]


def training_data(device: Device, seed: int) -> list[Row]:
    rng = np.random.default_rng([seed, DEVICES.index(device)])
    rows = []
    per_label = device.examples // len(device.labels)
    for label in device.labels:
        pool = [(f"{device.context} / {context} / {frame.format(signal)}", label)
                for signal in TARGET[label] for frame in TRAIN_FRAMES for context in TRAIN_CONTEXTS]
        rows.extend(pool[index] for index in rng.choice(len(pool), per_label, replace=False))
    return [rows[index] for index in rng.permutation(len(rows))]


def holdout(device: Device) -> list[Row]:
    return [(f"{device.context} / {frame.format(signal)}", label)
            for label, signals in enumerate(HOLDOUT_SIGNALS) for signal in signals for frame in HOLDOUT_FRAMES]


def examples() -> list[dict]:
    reports = (
        "A gap in ITCH multicast left the best bid and ask stale after the snapshot.",
        "The venue reset the FIX session while the gateway was waiting for a heartbeat.",
        "An IOC order was rejected for an invalid lot size during the opening auction.",
        "The post-close clearing ledger has an unmatched allocation and a cash balance discrepancy.",
    )
    return [{"text": report, "label": label} for label, report in zip(LABELS, reports, strict=True)]
