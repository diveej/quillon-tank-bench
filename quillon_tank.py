"""Quillon Enzymes · Tank 2 · the Tank Bench.

This file is the tank. It holds the equations, the costs and the run sheets for
Quillon's batches. The notebook downloads it and imports it; you write the
feeding rule.

The Tank Bench is a simulation. The equations are the standard fed-batch ones.
Some parameter values in them are published measurements and some were chosen
for this challenge; the notebook's "How the model works" cell lists which is
which.

What the model leaves out, on purpose:
  no pH control, no foam, no evaporation, no contamination
  one uniform tank, so no mixing gradients
  the yeast never mutate and the seed is never sick
  downstream (filtering, concentrating) is not modelled: the score stops at the
  harvest valve
"""

import hashlib
import inspect
import json
import math
import os
import random
import re

VERSION = "2.0"

# ----------------------------------------------------------------- the tank
V_START = 1200.0        # L of sugar water the tank starts with
V_STOP = 1950.0         # L: the tank is full, the batch ends whatever the rule says
T_STOP = 72.0           # h: the longest a batch may run
S_FEED = 600.0          # g of glucose per litre of feed
PUMP_MAX = 120.0        # L/h the feed pump can manage
PUMP_MIN = 0.0
STEP = 0.1              # h between readings: the rule is called every 6 minutes
DT = 0.005              # h, the integration step (18 seconds)

# ------------------------------------------------------------- the kinetics
QS_MAX = 2.943          # g glucose / g yeast / h
KS = 0.612              # g/L
QS_CRIT = 0.495         # g/g/h the yeast can breathe at most
KR = 1.0                # g/L: sugar left in the broth turns their breathing down
YXS_OX = 0.585          # g yeast per g of glucose they breathe
YXS_RED = 0.050         # g yeast per g of glucose that overflows to alcohol
YES = 0.4859            # g alcohol per g of glucose that overflows
MS = 0.030              # g/g/h just to stay alive
QE_MAX = 0.238          # g/g/h the fastest they burn alcohol back
KE = 0.5                # g/L
YXE = 0.7187            # g yeast per g of alcohol burnt back
YO2S = 0.444            # g oxygen per g of glucose breathed
YO2E = 2.08             # g oxygen per g of alcohol burnt
C_SAT = 0.00756         # g oxygen per litre the water holds when it is full
K_O = 0.000605          # g/L: 8 % of full. Stands in for the parts of a big
                        # tank the air has not reached yet.
KI_E = 25.0             # g/L of alcohol where growth stalls
KD = 0.025              # 1/h, enzyme lost to proteases in the broth
KD_E = 40.0             # g/L of alcohol that doubles that loss
KLA = 340.0             # 1/h, how fast this tank gets oxygen into the liquid
ALPHA = 0.0700          # g of enzyme per g of new yeast
AIR_VVM = 1.0           # litres of air a minute per litre of broth
X_SEED = 4.0            # g/L of yeast the seed tank hands over

# ---------------------------------------------------------------- the money
COST_FIXED = 9000.0     # $ to open a batch at all
COST_HOUR = 850.0       # $ an hour the tank runs
COST_SUGAR = 1.367      # $ a kg of glucose

# ----------------------------------------------------------------- run sheet
# Tank 2's run sheet, one row a batch: how much seed went in, the lag, the
# blower, the vial, and two numbers from the instrument log.
_SHEET = [
    (1.00, 0.0, 1.00, 1.00, 0, 0.0),
    (0.35, 0.5, 1.05, 1.00, 0, 0.0),
    (2.80, 0.0, 0.90, 1.00, 0, 0.0),
    (1.00, 2.0, 1.00, 1.00, 0, 0.0),
    (1.30, 0.0, 0.78, 1.00, 0, 0.0),
    (0.80, 1.0, 1.25, 0.88, 0, 0.0),
    (1.00, 0.0, 1.00, 1.05, 1, 7.0),
    (1.60, 2.0, 0.95, 1.00, 2, 4.0),
    (0.50, 0.0, 1.20, 1.10, 0, 0.0),
    (2.20, 1.5, 0.85, 0.95, 0, 0.0),
]
_PRACTICE = {
    "practice-1": (1.00, 0.0, 1.00, 1.00, 0, 0.0),
    "practice-2": (0.45, 0.0, 1.00, 1.00, 0, 0.0),
    "practice-3": (2.30, 0.0, 0.80, 1.00, 0, 0.0),
}
_NOISE_SEED = 20261221

MAX_RUNS = 4
ROUND2_RUNS = 3


# ======================================================================= model
def _derivs(X, S, E, V, kla, alpha, growing):
    """Return the rates at one instant, plus what the sensors would see."""
    qS = QS_MAX * S / (KS + S)
    if not growing:
        qS = min(qS, MS)

    # what they would take up if the air were free
    crit = QS_CRIT / (1.0 + (S / KR) ** 2)
    want_glc = min(qS, crit)
    want_eth = QE_MAX * E / (KE + E)
    want_eth = min(want_eth, max(crit - want_glc, 0.0) * 0.667)
    if not growing:
        want_eth = 0.0

    # how much oxygen the broth holds: what the air puts in equals what the
    # yeast take out, and they take it out more slowly as it runs low
    need = (want_glc * YO2S + want_eth * YO2E) * X
    b = -(kla * C_SAT - kla * K_O - need)
    c = -kla * C_SAT * K_O
    C = (-b + math.sqrt(b * b - 4.0 * kla * c)) / (2.0 * kla)
    C = max(0.0, min(C_SAT, C))
    got = need * C / (K_O + C) if (K_O + C) > 0 else 0.0

    o2_glc = want_glc * YO2S * X
    if got >= o2_glc:
        qS_ox = want_glc
        qE_cons = min(want_eth, (got - o2_glc) / (YO2E * X)) if X > 1e-9 else 0.0
    else:
        qS_ox = got / (YO2S * X) if X > 1e-9 else 0.0
        qE_cons = 0.0

    qS_of = max(qS - qS_ox, 0.0)
    qE_prod = qS_of * YES

    mu = YXS_OX * (qS_ox - MS) + YXS_RED * qS_of + YXE * qE_cons
    mu = max(mu, 0.0) / (1.0 + (E / KI_E) ** 2)
    if not growing:
        mu = 0.0
    qP = alpha * mu

    do_frac = C / C_SAT

    # off-gas carbon dioxide, as a percentage of the air coming out
    cer = (qS_ox * YO2S * X * V / 32.0) \
        + (qS_of * X * V / 180.16 * 2.0) \
        + (qE_cons * YO2E * X * V / 32.0 * 0.667)
    air_mol = AIR_VVM * V * 60.0 / 22.4           # mol of air an hour
    co2_pct = 100.0 * cer / air_mol if air_mol > 0 else 0.0

    return qS, qS_ox, qS_of, qE_prod, qE_cons, mu, qP, do_frac, co2_pct


def _blank_sensors():
    return {"hours": [], "do": [], "co2": [], "ethanol": [], "volume": [], "feed": []}


def _run(rule, spec, index, plant=False):
    """Run one batch. `spec` is a run-sheet row. Returns the report dict."""
    seed_mult, lag, air, yield_mult, probe, probe_h = spec
    kla = KLA * air
    alpha = ALPHA * yield_mult

    X = X_SEED * seed_mult
    S = 0.20
    E = 0.0
    P = 0.0
    V = V_START
    t = 0.0
    sugar_kg = 0.0

    rs = random.Random(_NOISE_SEED + index * 7919)
    do_read = 100.0
    eth_read = 0.0
    co2_read = 0.0

    tr = {"t": [], "feed": [], "do": [], "co2": [], "ethanol": [],
          "S": [], "X": [], "P": [], "E": [], "volume": []}
    past = []
    feed = 0.0
    feeds = []
    ended = "limit-time"
    capped_at = None
    stuck_do = None
    stuck_eth = None
    decisions = []

    while t < T_STOP - 1e-9:
        growing = t >= lag
        _, _, _, _, _, _, _, do_frac, co2_pct = _derivs(X, S, E, V, kla, alpha, growing)

        do_true = 100.0 * do_frac
        do_read += (do_true - do_read) * (1.0 - math.exp(-STEP / 0.1))
        eth_read += (E - eth_read) * (1.0 - math.exp(-STEP / 0.1))
        # the off-gas analyser is the slowest and noisiest of the three: the
        # headspace has to flush before a change reaches it
        co2_read += (co2_pct - co2_read) * (1.0 - math.exp(-STEP / 0.30))

        do_show = max(0.0, min(100.0, do_read + rs.gauss(0.0, 0.8)))
        co2_show = max(0.0, co2_read + rs.gauss(0.0, 0.16))
        eth_show = max(0.0, round((eth_read + rs.gauss(0.0, 0.04)) * 10.0) / 10.0)

        if probe == 2 and t >= probe_h:
            if stuck_do is None:
                stuck_do = round(do_read, 1)
            do_show = stuck_do
        if probe == 1 and t >= probe_h:
            if stuck_eth is None:
                stuck_eth = round(eth_read, 1)
            eth_show = stuck_eth

        now = {"hours": round(t, 4), "do": round(do_show, 1),
               "co2": round(co2_show, 2), "ethanol": round(eth_show, 1),
               "volume": round(V, 1), "feed": round(feed, 2)}

        tr["t"].append(t)
        tr["do"].append(now["do"])
        tr["co2"].append(now["co2"])
        tr["ethanol"].append(now["ethanol"])
        tr["S"].append(S)
        tr["X"].append(X)
        tr["P"].append(P)
        tr["E"].append(E)
        tr["volume"].append(V)

        try:
            answer = rule(dict(now), list(past))
        except KeyError as exc:                        # a misspelled reading
            raise _RuleError(
                "KeyError: %s. There is no reading called that. The names are "
                "do, co2, ethanol, volume, hours and feed." % exc) from exc
        except Exception as exc:                       # the student's own bug
            raise _RuleError("%s: %s" % (type(exc).__name__, exc)) from exc

        past.append(dict(now))

        if isinstance(answer, str):
            if answer.strip().lower() == "harvest":
                ended = "harvest"
                tr["feed"].append(feed)
                break
            raise _BadValue(repr(answer))
        if answer is None:
            raise _BadValue("None")
        if isinstance(answer, bool):
            raise _BadValue(repr(answer))
        try:
            new_feed = float(answer)
        except (TypeError, ValueError):
            raise _BadValue(repr(answer)) from None
        if new_feed != new_feed or new_feed in (float("inf"), float("-inf")):
            raise _BadValue(repr(answer))
        if new_feed < PUMP_MIN:
            raise _BadValue("%g" % new_feed)
        if new_feed > PUMP_MAX:
            capped_at = max(capped_at or 0.0, new_feed)
            new_feed = PUMP_MAX

        feed = new_feed
        feeds.append(feed)
        decisions.append(round(feed, 2))
        tr["feed"].append(feed)

        # ---- integrate STEP hours with the feed held at `feed`
        steps = int(round(STEP / DT))
        for _ in range(steps):
            growing = t >= lag
            qS, qS_ox, qS_of, qE_prod, qE_cons, mu, qP, _, _ = _derivs(
                X, S, E, V, kla, alpha, growing)
            F = feed
            dV = F
            dX = mu * X - X * F / V
            dS = F * (S_FEED - S) / V - qS * X
            dE = (qE_prod - qE_cons) * X - E * F / V
            kd = KD * (1.0 + (E / KD_E) ** 2)
            dP = qP * X - kd * P - P * F / V
            X = max(0.0, X + dX * DT)
            S = max(0.0, S + dS * DT)
            E = max(0.0, E + dE * DT)
            P = max(0.0, P + dP * DT)
            V = V + dV * DT
            sugar_kg += F * S_FEED * DT / 1000.0
            t += DT
            if V >= V_STOP:
                ended = "limit-volume"
                break
        if ended == "limit-volume":
            break

    hours = t
    enzyme_g = P * V
    cost = COST_FIXED + COST_HOUR * hours + COST_SUGAR * sugar_kg
    score = enzyme_g / cost if cost > 0 else 0.0

    return Report({
        "name": None,
        "index": index,
        "hours": hours,
        "enzyme_g": enzyme_g,
        "enzyme_kg": enzyme_g / 1000.0,
        "cost": cost,
        "sugar_kg": sugar_kg,
        "feed_L": sugar_kg * 1000.0 / S_FEED,
        "score": score,
        "ended": ended,
        "feed_start": feeds[0] if feeds else 0.0,
        "feed_max": max(feeds) if feeds else 0.0,
        "feed_min": min(feeds) if feeds else 0.0,
        "capped_at": capped_at,
        "final_X": X,
        "final_V": V,
        "final_P": P,
        "peak_E": max(tr["E"]) if tr["E"] else 0.0,
        "peak_S": max(tr["S"]) if tr["S"] else 0.0,
        "min_do": min(tr["do"]) if tr["do"] else 0.0,
        "max_co2": max(tr["co2"]) if tr["co2"] else 0.0,
        "traces": tr,
        "decisions": decisions,
        "plant": plant,
        "round": None,
        "run": None,
    })


class _RuleError(Exception):
    """The student's rule raised, so no batch ran."""


class _BadValue(Exception):
    """The rule returned something that is not a feed rate."""


def _bad_value_lines(err, scored=False):
    """One explanation, used by every cell that runs a rule (problem 9)."""
    return [
        'Your rule returned %s. Use a number from %.0f to %.0f, or the word '
        '"harvest".' % (err, PUMP_MIN, PUMP_MAX),
        "No scored run was used." if scored else "No batch ran.",
        "Fix Cell 2, play it, then try again.",
    ]


def _error_lines(err, scored=False):
    return [
        "Your rule stopped with an error.",
        "  %s" % err,
        "No scored run was used." if scored else "No batch ran.",
        "Fix Cell 2, play it, then try again.",
    ]


class Report(dict):
    """A batch report. Printing one gives a line, not 3,000 (problem 14)."""

    def __repr__(self):
        return "<batch %s - %.1f h, %.2f kg, %.4f g/$>" % (
            self.get("name"), self.get("hours", 0.0),
            self.get("enzyme_kg", 0.0), self.get("score", 0.0))


# ============================================================ the plant's table
def plant_rule(now, past):
    """Quillon's current settings: the feed table taped to the control panel."""
    h = now["hours"]
    if h >= 36.0:
        return "harvest"
    if h < 6.0:
        return 6.0
    if h < 12.0:
        return 14.0
    if h < 24.0:
        return 22.0
    return 26.0


# ================================================================ run a batch
def _spec_for(name):
    if name in _PRACTICE:
        return _PRACTICE[name], list(_PRACTICE).index(name) + 101
    raise KeyError(name)


_START_NOTE = {
    "practice-1": "  This batch started with 4.8 kg of yeast and the blower at "
                  "its normal setting.",
    "practice-2": "  This batch started with 2.2 kg of yeast and the blower at "
                  "its normal setting.",
    "practice-3": "  This batch started with 11.0 kg of yeast, and the blower "
                  "was running 20 % below normal.",
}


def _summary(report, name, plant_score=None):
    lines = []
    lines.append("Batch %s finished." % name)
    if name in _START_NOTE:
        lines.append(_START_NOTE[name])
    who = {"harvest": "harvested on its own",
           "limit-time": "was stopped at the 72 hour limit",
           "limit-volume": "was stopped because the tank was full"}[report["ended"]]
    lines.append("  Your rule ran for %.1f hours and %s." % (report["hours"], who))
    if report["ended"] == "limit-time":
        lines.append("  Your rule never harvested, so the bench stopped the batch "
                     "at the 72 hour limit.")
    if report["ended"] == "limit-volume":
        lines.append("  The tank reached %d litres, which is full, so the bench "
                     "ended the batch." % int(V_STOP))
    lines.append("  Feed rate: started at %.1f L/h, highest %.1f L/h, lowest %.1f L/h."
                 % (report["feed_start"], report["feed_max"], report["feed_min"]))
    if report["capped_at"]:
        lines.append("  Your rule asked for %.1f L/h. The feed pump tops out at "
                     "%.1f L/h, so the bench fed %.1f L/h."
                     % (report["capped_at"], PUMP_MAX, PUMP_MAX))
    lines.append("  Yeast in the tank at the end: %.0f kg."
                 % (report["final_X"] * report["final_V"] / 1000.0))
    lines.append("  Enzyme: %.1f kg." % report["enzyme_kg"])
    lines.append("  Cost: $%s." % format(int(round(report["cost"])), ","))
    lines.append("  Score: %.4f grams per dollar." % report["score"])
    if plant_score is not None:
        lines.append("  The taped chart on this batch: %.4f grams "
                     "per dollar." % plant_score)
    return "\n".join(lines)


def _against(old, new, name):
    """Say what changed between this run and the last one on the same batch."""
    lines = ["", "  Against your last run on %s:" % name]
    dh = new["hours"] - old["hours"]
    if abs(dh) >= 0.05:
        lines.append("    Hours: %.1f to %.1f. That is %.1f %s hours, at $%d "
                     "an hour, so $%s %s."
                     % (old["hours"], new["hours"], abs(dh),
                        "more" if dh > 0 else "fewer", int(COST_HOUR),
                        format(int(round(abs(dh) * COST_HOUR)), ","),
                        "more" if dh > 0 else "less"))
    else:
        lines.append("    Hours: %.1f, the same as last time." % new["hours"])
    de = new["enzyme_kg"] - old["enzyme_kg"]
    if abs(de) >= 0.005:
        lines.append("    Enzyme: %.2f kg to %.2f kg. That is %.2f kg %s."
                     % (old["enzyme_kg"], new["enzyme_kg"], abs(de),
                        "more" if de > 0 else "less"))
    else:
        lines.append("    Enzyme: %.2f kg, the same as last time."
                     % new["enzyme_kg"])
    dc = new["cost"] - old["cost"]
    lines.append("    Cost: $%s to $%s. That is $%s %s."
                 % (format(int(round(old["cost"])), ","),
                    format(int(round(new["cost"])), ","),
                    format(int(round(abs(dc))), ","),
                    "more" if dc > 0 else "less"))
    ds = new["score"] - old["score"]
    word = "better" if ds > 0 else ("worse" if ds < 0 else "the same")
    lines.append("    Score: %.4f to %.4f. That is %s."
                 % (old["score"], new["score"], word))
    return "\n".join(lines)


def run_batch(rule, name="practice-1", quiet=False, draw=True):
    """Run one practice batch with your rule. Prints what happened, then draws it."""
    if name not in _PRACTICE:
        print("The practice batches are practice-1, practice-2 and practice-3.")
        return None
    spec, idx = _spec_for(name)
    try:
        report = _run(rule, spec, idx)
    except _BadValue as err:
        for line in _bad_value_lines(err):
            print(line)
        return None
    except _RuleError as err:
        for line in _error_lines(err):
            print(line)
        return None
    report["name"] = name
    previous = _LAST["practice"].get(name)
    _LAST["practice"][name] = report
    plant = _run(plant_rule, spec, idx, plant=True)
    report["plant_score"] = plant["score"]
    if not quiet:
        print(_summary(report, name, plant["score"]))
        if previous is not None:
            print(_against(previous, report, name))
    if draw and not quiet:
        plot(report)
    return report


def run_practice(rule):
    """Run your rule on all three practice batches and print one row each."""
    rows = []
    for name in ("practice-1", "practice-2", "practice-3"):
        spec, idx = _spec_for(name)
        try:
            r = _run(rule, spec, idx)
        except _BadValue as err:
            for line in _bad_value_lines(err):
                print(line)
            return None
        except _RuleError as err:
            for line in _error_lines(err):
                print(line)
            return None
        r["name"] = name
        _LAST["practice"][name] = r
        r["plant_score"] = _run(plant_rule, spec, idx, plant=True)["score"]
        rows.append(r)
    print("Your rule on the three practice batches")
    print("  %-12s %7s %10s %12s %10s %10s" %
          ("batch", "hours", "enzyme", "cost", "yours", "taped chart"))
    for r in rows:
        print("  %-12s %7.1f %9.1f kg %12s %10.4f %10.4f" %
              (r["name"], r["hours"], r["enzyme_kg"],
               "$" + format(int(round(r["cost"])), ","),
               r["score"], r["plant_score"]))
    print("  Grams per dollar is enzyme divided by cost. Higher is better.")
    return rows


# ==================================================================== drawing
def plot(report):
    """Draw the feed line, the three sensors, and what the sensors could not see."""
    import matplotlib.pyplot as plt
    tr = report["traces"]
    t = tr["t"]
    fig, ax = plt.subplots(5, 1, figsize=(9.5, 11.0), sharex=True)
    title = "Quillon Enzymes · Tank 2 · batch %s" % (report["name"] or "?")
    if report.get("round") and report.get("run"):
        title += "  ·  round %d, scored run %d" % (report["round"], report["run"])
    fig.suptitle(title, fontsize=13, y=0.995)

    ax[0].step(t, tr["feed"][:len(t)], where="post", color="#b26a00", lw=1.8)
    ax[0].set_ylabel("feed\nL/h")
    ax[0].set_title("What your rule did", loc="left", fontsize=10)

    ax[1].plot(t, tr["ethanol"], color="#1b6ca8", lw=1.4)
    ax[1].set_ylabel("ethanol\ng/L")
    ax[2].plot(t, tr["do"], color="#2e7d32", lw=1.4)
    ax[2].set_ylabel("dissolved\noxygen %")
    ax[2].set_ylim(0, 105)
    ax[3].plot(t, tr["co2"], color="#6a1b9a", lw=1.4)
    ax[3].set_ylabel("off-gas\nCO2 %")
    ax[1].set_title("What the sensors read", loc="left", fontsize=10)

    ax[4].plot(t, tr["S"], color="#c62828", lw=1.4, label="sugar in the tank, g/L")
    ax[4].plot(t, tr["X"], color="#455a64", lw=1.4, label="yeast, g/L")
    ax[4].plot(t, [p * 10 for p in tr["P"]], color="#ef6c00", lw=1.4,
               label="enzyme, g/L × 10")
    ax[4].set_ylabel("the tank,\nas it really was")
    ax[4].legend(fontsize=8, loc="upper left")
    ax[4].set_xlabel("hours")
    ax[4].set_title("The tank, as it really was", loc="left", fontsize=10)

    label = {"harvest": "harvested", "limit-time": "stopped at the limit",
             "limit-volume": "stopped at the limit"}[report["ended"]]
    for a in ax:
        a.axvline(report["hours"], color="#444444", lw=1.0, ls=":")
        a.grid(alpha=0.25)
    ax[0].annotate(label, (report["hours"], ax[0].get_ylim()[1] * 0.92),
                   ha="right", fontsize=9, color="#444444")
    fig.tight_layout()
    plt.show()


def harvest_demo():
    """Run one fixed rule on practice-1 twice, harvesting at 24 h and at 44 h.

    Everything else is identical, so the only difference is the harvest hour.
    """
    def _demo(stop):
        def rule(now, past):
            if now["hours"] >= stop:
                return "harvest"
            feed = now["feed"] or 3.0
            feed = feed * (0.97 if now["ethanol"] > 0.5 else 1.03)
            return max(2.0, min(PUMP_MAX, feed))
        return rule

    spec = _PRACTICE["practice-1"]
    a = _run(_demo(24), spec, 101)
    b = _run(_demo(44), spec, 101)
    print("The same rule on practice-1, twice. Only the harvest hour changed.")
    print()
    print("  harvest at 24 hours:  %.2f kg of enzyme   $%s   %.4f grams per dollar"
          % (a["enzyme_kg"], format(int(round(a["cost"])), ","), a["score"]))
    print("  harvest at 44 hours:  %.2f kg of enzyme   $%s   %.4f grams per dollar"
          % (b["enzyme_kg"], format(int(round(b["cost"])), ","), b["score"]))
    print()
    dkg = b["enzyme_kg"] - a["enzyme_kg"]
    dcost = b["cost"] - a["cost"]
    print("  Those 20 extra hours made %.2f kg more enzyme." % dkg)
    print("  They cost $%s." % format(int(round(dcost)), ","))
    print("  So the extra hours bought grams at %.4f grams per dollar."
          % (dkg * 1000.0 / dcost))
    print("  The first %.0f hours bought them at %.4f."
          % (a["hours"], a["score"]))
    print("  The score went %s, from %.4f to %.4f."
          % ("down" if b["score"] < a["score"] else "up", a["score"], b["score"]))
    return a, b


def _card_code_of(reports, card):
    """The code these ten batches would print on that card."""
    return _code(card["medal"] or "NONE", [r["score"] for r in reports],
                 card["round"], card["run"])


def plot_batch(n, rule=None):
    """Draw one batch of a scored run you have already earned.

    plot_batch(1, my_rule) to plot_batch(10, my_rule). The batch numbers are the
    row numbers on your score card. This never spends a scored run. In a new
    session it replays the rule in Cell 2 on the same ten batches, free — but it
    draws them only when they come out as the card you earned, so a picture on
    your screen is never from some other rule (problems 3 and 4).
    """
    try:
        n = int(n)
    except (TypeError, ValueError):
        print("Give plot_batch a row number from your card, from 1 to 10.")
        return None
    _load_state()
    chosen = _chosen_card()
    if chosen is None:
        print("No score card yet, so there are no batches to draw. Cell 7 runs "
              "the ten and earns your card. Run that once first.")
        print("Nothing here previews the ten before you have earned them.")
        return None

    # Every picture is checked against the card it will be labelled with, every
    # time, because Cell 2 may have changed since the last one was drawn.
    if rule is not None:
        try:
            reports = _ten(rule)
        except _BadValue as err:
            for line in _bad_value_lines(err):
                print(line)
            return None
        except _RuleError as err:
            for line in _error_lines(err):
                print(line)
            return None
        held = None
        for c in _STATE["cards"]:
            if _card_code_of(reports, c) == c["code"]:
                held = c
                break
        if held is None:
            print("These ten are not the ten on any card you have earned, so the "
                  "bench has not drawn them.")
            print("Cell 2 is not the rule that made a card. Run Cell 9, copy the "
                  "rule it prints back into Cell 2, play Cell 2, then run this cell "
                  "again. No scored run is spent by any of that.")
            _LAST["reports"], _LAST["card"] = [], None
            return None
        for r in reports:
            r["round"], r["run"] = held["round"], held["run"]
        _LAST["reports"], _LAST["card"] = reports, held
        print("These ten match your card: round %d, scored run %d, code %s."
              % (held["round"], held["run"], held["code"]))
    else:
        reports = _LAST["reports"]
        held = _LAST.get("card")
        if not (reports and held
                and _card_code_of(reports, held) == held["code"]):
            print("No checked pictures in this session yet.")
            print("Run Cell 9. It prints the rule that made your chosen card.")
            print("Put that rule back in Cell 2, play Cell 2, then run this "
                  "cell as plot_batch(%d, my_rule)." % n)
            print("That redraws for free. Don't press Cell 7 again.")
            return None

    if not 1 <= n <= len(reports):
        print("Your card has rows 1 to %d. plot_batch(%s) is outside that."
              % (len(reports), n))
        return None
    report = reports[n - 1]
    print("Batch %d from round %d, scored run %d."
          % (n, held["round"], held["run"]))
    print("  It ran for %.1f hours and made %.1f kg of enzyme, at %.4f grams "
          "per dollar." % (report["hours"], report["enzyme_kg"],
                           report["score"]))
    plot(report)
    return report


def compare_demo():
    """Two practice batches, side by side, from one fixed rule. Nothing labelled.

    Both are run with the same rule and are the same for every student. One of
    them went worse than the other. Which one, and why, is yours to work out.
    """
    def rule(now, past):
        if now["hours"] >= 30.0:
            return "harvest"
        feed = now["feed"] or 3.0
        feed = feed * (0.97 if now["ethanol"] > 0.5 else 1.03)
        return max(2.0, min(PUMP_MAX, feed))

    pairs = [("A", (1.00, 0.0, 1.00, 1.00, 0, 0.0)),
             ("B", (1.00, 0.0, 1.00, 1.00, 1, 7.0))]
    out = []
    for label, spec in pairs:
        r = _run(rule, spec, 901 if label == "A" else 902)
        r["name"] = "practice " + label
        out.append(r)
    print("Two practice batches, A and B, with the same rule on both.")
    print("One of them came out worse. Nothing here is labelled, and nothing")
    print("here is from your own card. Take one panel at a time: does each")
    print("line in B move about the same way as the same line in A?")
    for r in out:
        plot(r)
    return out


# =============================================================== scored runs
_STATE = {"runs": 0, "round": 1, "cards": [], "seen": [], "path": None,
          "saving": False}
_LAST = {"reports": [], "practice": {}, "card": None}


def _store_dir():
    try:
        from google.colab import drive                      # noqa
        if not os.path.isdir("/content/drive/MyDrive"):
            print("Cell 1 can save your attempts in your own Google Drive, so your "
                  "run count survives a restart. If it asks to connect to Drive, "
                  "that is this. You can say no and keep your own count instead.")
            drive.mount("/content/drive")
        if os.path.isdir("/content/drive/MyDrive"):
            d = "/content/drive/MyDrive/Quillon"
            os.makedirs(d, exist_ok=True)
            return d
    except Exception:
        pass
    return None


def _load_state():
    if _STATE["path"] is None:
        d = _store_dir()
        if d:
            _STATE["path"] = os.path.join(d, "tank_runs.json")
            _STATE["saving"] = True
        else:
            _STATE["path"] = "/content/tank_runs.json" if os.path.isdir("/content") \
                else os.path.join(os.path.expanduser("~"), ".tank_runs.json")
            _STATE["saving"] = False
    try:
        with open(_STATE["path"]) as fh:
            data = json.load(fh)
    except Exception:
        return
    # history belongs to one bench version only (problem 10)
    if str(data.get("version", "")) != VERSION:
        return
    for key in ("runs", "round", "cards", "seen"):
        if key in data:
            _STATE[key] = data[key]


def _save_state():
    try:
        with open(_STATE["path"], "w") as fh:
            payload = {k: _STATE[k] for k in ("runs", "round", "cards", "seen")}
            payload["version"] = VERSION
            json.dump(payload, fh)
    except Exception:
        _STATE["saving"] = False


def _first_name(you):
    raw = (you or "").strip()
    letters = "".join(ch for ch in raw if ch.isalpha())
    if len(letters) < 2:
        return "Engineer", "engineer"
    shown = raw.split()[0]
    filename = "_".join(
        "".join(ch for ch in part if ch.isalnum()).lower()
        for part in raw.split() if any(ch.isalnum() for ch in part))
    return shown, (filename or "engineer")


def _bands():
    """The plant's own total on the ten, used for Bronze and the per-batch test."""
    out = []
    total_g = 0.0
    total_c = 0.0
    for i, spec in enumerate(_SHEET):
        r = _run(plant_rule, spec, i, plant=True)
        out.append(r["score"])
        total_g += r["enzyme_g"]
        total_c += r["cost"]
    return out, total_g / total_c, total_g


_PLANT_CACHE = {}


def _plant_numbers():
    if "per" not in _PLANT_CACHE:
        per, total, grams = _bands()
        _PLANT_CACHE.update({"per": per, "total": total, "grams": grams})
    return _PLANT_CACHE


# The medal lines, set from the model (research/band-runs.md).
SILVER_KG = 34.0          # kg of enzyme across the ten batches together
GOLD_BEST = 0.1258        # g/$ of the best rule we know
GOLD_MARGIN = 0.90        # Gold is within 10 % of it
GOLD_WORST = 0.50         # and no single batch under half your own average

MEDAL_RANK = {None: 0, "BRONZE": 1, "SILVER": 2, "GOLD": 3}

READING_NAMES = {"ethanol": "alcohol", "do": "dissolved oxygen",
                 "co2": "off-gas CO2", "volume": "volume"}


def _medal(total_score, total_kg, per_batch, plant_per):
    plant = _plant_numbers()["total"]
    if total_score <= plant:
        return None
    if total_kg < SILVER_KG:
        return "BRONZE"
    if total_score >= GOLD_BEST * GOLD_MARGIN and \
            min(per_batch) >= GOLD_WORST * total_score:
        return "GOLD"
    return "SILVER"


def _code(medal, per_batch, rnd, run_no):
    raw = "|".join(["%.5f" % s for s in per_batch] +
                   [str(medal), str(rnd), str(run_no)])
    h = hashlib.sha256(raw.encode()).hexdigest().upper()
    return "QE-%s-%s" % (h[0:4], h[4:6] + h[8:9])


# ------------------------------------------------- is this rule the student's?
# Two different moves per reading, so a rule that happens to be blind to one of
# them is still caught by the other (a parity test survived a whole-number move).
_SHIFT = {
    "ethanol": [lambda v: v + 7.3, lambda v: v * 0.5 + 1.1],
    "do": [lambda v: max(0.0, 100.0 - v), lambda v: v * 0.5 + 7.3],
    "co2": [lambda v: v + 2.53, lambda v: v * 0.5 + 1.31],
    "volume": [lambda v: v + 317.0, lambda v: v * 0.5 + 211.0],
}


def _fingerprint_run(rule, spec, index, shift_key=None, which=0):
    """What the rule decided on one batch, optionally with one reading moved."""
    if shift_key is None:
        inner = rule
    else:
        f = _SHIFT[shift_key][which]

        def inner(now, past):
            now = dict(now)
            now[shift_key] = f(now[shift_key])
            past = [dict(p, **{shift_key: f(p[shift_key])}) for p in past]
            return rule(now, past)

    r = _run(inner, spec, index)
    return (tuple(r["decisions"]), round(r["hours"], 3))


def reads_of(rule):
    """Which readings this rule's feed actually depends on.

    Runs practice-1 once as written, then again with each reading moved, and
    sees whether the rule fed any differently. A rule that feeds the same litres
    whatever the tank reads is a timetable, not a rule.
    """
    spec, index = _PRACTICE["practice-1"], 101
    base = _fingerprint_run(rule, spec, index)
    found = []
    for key in ("ethanol", "do", "co2", "volume"):
        for which in (0, 1):
            if _fingerprint_run(rule, spec, index, key, which) != base:
                found.append(key)
                break
    return found


def _behaviour(rule):
    """How this rule feeds all three practice batches, to the litre and the hour."""
    out = []
    for name in ("practice-1", "practice-2", "practice-3"):
        spec, index = _spec_for(name)
        out.append(_fingerprint_run(rule, spec, index))
    return tuple(out)


_EXAMPLE_BEHAVIOUR = {}


def _example_behaviour():
    if not _EXAMPLE_BEHAVIOUR:
        for name, text in EXAMPLE_RULES.items():
            ns = {}
            exec(compile(text, "<example>", "exec"), ns)       # noqa: S102
            _EXAMPLE_BEHAVIOUR[_behaviour(ns["my_rule"])] = name
    return _EXAMPLE_BEHAVIOUR


def _norm_source(text):
    """Source with comments, docstrings, blank lines and spacing taken out."""
    text = re.sub(r'("""|\'\'\')(?:.|\n)*?\1', "", text)
    out = []
    for line in text.splitlines():
        line = re.sub(r"#.*$", "", line)
        line = re.sub(r"\s+", "", line)
        if line:
            out.append(line)
    return "\n".join(out)


# the two rules the videos put on screen. A card is not drawn for either of them
# unchanged: they are practice (problem 1).
EXAMPLE_RULES = {
    "the Mission 2 example": '''def my_rule(now, past):
    if now["hours"] >= 36:
        return "harvest"
    else:
        return 10.0''',
    "the Mission 3 example": '''def my_rule(now, past):
    feed = now["feed"] or 3.0
    if now["ethanol"] > 0.5:
        feed = feed * 0.97
    else:
        feed = feed * 1.03
    feed = max(2.0, min(120.0, feed))
    if now["hours"] >= 24:
        return "harvest"
    return feed''',
    "Quillon's taped feed table": '''def my_rule(now, past):
    hours = now["hours"]
    if hours >= 36:
        return "harvest"
    if hours < 6:
        return 6.0
    if hours < 12:
        return 14.0
    if hours < 24:
        return 22.0
    return 26.0''',
}


def _rule_source(rule):
    """The whole of the student's Cell 2, however this notebook is being run.

    The whole cell, not just the function: a rule can use a name set on a line
    above `def`, and a card has to carry everything needed to run it again.
    """
    try:
        import IPython
        shell = IPython.get_ipython()
        if shell is not None:
            for cell in reversed(list(shell.user_ns.get("In", []))):
                if re.search(r"^def\s+my_rule\s*\(", cell or "", re.M):
                    return cell.rstrip() + "\n"
    except Exception:
        pass
    try:
        return inspect.getsource(rule)
    except Exception:
        pass
    return ""


_SRC_STUBS = ("submit", "run_batch", "run_practice", "plot", "plot_batch",
              "harvest_demo", "compare_demo", "show_card", "round_two",
              "ready", "runs_left", "restore_card")


def rule_from_source(src):
    """Build the rule from saved Cell 2 text, or raise. Calls in it do nothing."""
    ns = {k: (lambda *a, **k: None) for k in _SRC_STUBS}
    exec(compile(src, "<cell 2>", "exec"), ns)                      # noqa: S102
    fn = ns.get("my_rule")
    if not callable(fn):
        raise ValueError("no my_rule")
    return fn


def _src_runs(src):
    """Does the saved Cell 2 text run a batch on its own? (problem 3)"""
    if not (src or "").strip():
        return False
    try:
        spec, idx = _spec_for("practice-1")
        _run(rule_from_source(src), spec, idx)
    except Exception:
        return False
    return True


def _which_example(rule):
    """The name of the on-screen example this rule still is, or None.

    Checked two ways, because a retyped copy is still a copy: the text of cell 2,
    and what the rule actually does on the three practice batches.
    """
    src = _norm_source(_rule_source(rule))
    if src:
        for name, text in EXAMPLE_RULES.items():
            if src == _norm_source(text):
                return name
    try:
        return _example_behaviour().get(_behaviour(rule))
    except Exception:
        return None


def _ten(rule):
    """Run the whole month. Raises before anything is saved (problem 9)."""
    reports = []
    for i, spec in enumerate(_SHEET):
        r = _run(rule, spec, i)
        r["name"] = "batch %d" % (i + 1)
        reports.append(r)
    return reports


def _chosen_card():
    """The card Mission 5 turns in: highest medal, then best grams per dollar."""
    if not _STATE["cards"]:
        return None
    return max(_STATE["cards"],
               key=lambda c: (MEDAL_RANK.get(c.get("medal"), 0),
                              c["total_score"]))


def _card_file(card):
    return "%s_scorecard_round%d_run%d.png" % (card["file"], card["round"],
                                               card["run"])


def submit(rule, you=""):
    """Run your rule on the ten batches Quillon has not shown you. Spends one run."""
    _load_state()
    limit = MAX_RUNS if _STATE["round"] == 1 else ROUND2_RUNS
    if _STATE["runs"] >= limit:
        if _STATE["round"] == 1:
            print("You have used all %d scored runs of round 1." % MAX_RUNS)
            if _eligible_for_round_two():
                print("Turn in your best card for feedback, or run round_two() "
                      "in Cell 10 for %d more runs on the same ten batches."
                      % ROUND2_RUNS)
            else:
                print("Run Cell 9 and turn in your best card.")
        else:
            print("You have used all %d scored runs of round 2. Run Cell 9 and "
                  "turn in your best card." % ROUND2_RUNS)
        return None

    # ---- the supplied examples are practice. No card, and no run spent.
    which = _which_example(rule)
    if which is not None:
        print("Practice only: Cell 2 still holds %s." % which)
        print("Your run is still available. Use your own rule, built from a "
              "reading the tank gives you.")
        print("No scored run was used.")
        return None

    # ---- the whole run has to work before anything is saved (problem 9)
    try:
        reads = reads_of(rule)
        reports = _ten(rule)
    except _BadValue as err:
        for line in _bad_value_lines(err, scored=True):
            print(line)
        return None
    except _RuleError as err:
        for line in _error_lines(err, scored=True):
            print(line)
        return None

    if not reads:
        print("Practice only: your rule fed the same litres whatever the tank "
              "read. That is a timetable, not a rule.")
        print("Your run is still available. Use at least one reading from now "
              "to decide the feed.")
        print("No scored run was used.")
        return None

    fingerprint = hashlib.sha256(
        json.dumps([r["decisions"] for r in reports]).encode()).hexdigest()
    if fingerprint in _STATE["seen"]:
        print("This rule made exactly the same feed decisions as a run you have "
              "already used, so the bench did not spend a run on it.")
        print("Change something in my_rule, run that cell, then run this one again.")
        return None

    total_g = sum(r["enzyme_g"] for r in reports)
    total_c = sum(r["cost"] for r in reports)
    total_score = total_g / total_c
    per = [r["score"] for r in reports]
    plant = _plant_numbers()
    medal = _medal(total_score, total_g / 1000.0, per, plant["per"])

    # ---- accepted: now, and only now, the counter and the pictures move
    _STATE["runs"] += 1
    _STATE["seen"].append(fingerprint)
    run_no = _STATE["runs"]
    shown, fname = _first_name(you)
    code = _code(medal or "NONE", per, _STATE["round"], run_no)
    rule_src = _rule_source(rule)
    src_ok = _src_runs(rule_src)
    card = {"name": shown, "file": fname, "round": _STATE["round"], "run": run_no,
            "src_ok": src_ok,
            "per": per, "hours": [r["hours"] for r in reports],
            "kg": [r["enzyme_kg"] for r in reports],
            "cost": [r["cost"] for r in reports],
            "total_g": total_g, "total_c": total_c, "total_score": total_score,
            "shape": _shape(reports[0], 0),
            "medal": medal, "code": code, "reads": reads, "rule_src": rule_src}
    _STATE["cards"].append(card)
    _save_state()
    for r in reports:
        r["round"], r["run"] = card["round"], card["run"]
    _LAST["reports"] = reports
    _LAST["card"] = card

    print("Scored run %d of %d, round %d." % (run_no, limit, _STATE["round"]))
    if not src_ok:
        print("Note: Cell 9 can only print what is in Cell 2, and what is in Cell 2 "
              "does not run on its own. If your rule uses a name you set in another "
              "cell, move that line into Cell 2 and play Cell 2 before you turn the "
              "notebook in.")
    if not _STATE["saving"]:
        print("The bench could not save to your Drive this session, so the run "
              "count restarts if the runtime restarts. Write down that you are on "
              "run %d of %d, and keep the card it downloads." % (run_no, limit))
        print("Before you close this tab, keep this pair together: the PNG below "
              "and the rule in Cell 2 that made it. Paste that rule into a note or "
              "a doc with the card's file name. Cell 12 puts the card back from "
              "those two, free.")
    for r in reports:
        if r["ended"] == "limit-time":
            print("  One batch never harvested, so the bench stopped it at the 72 "
                  "hour limit.")
            break
    _draw_card(card)
    _download(card)
    left = limit - run_no
    if left == 0 and _STATE["round"] == 1 and _eligible_for_round_two():
        print("No medal yet, and that was your last run of round 1. Turn in your "
              "best card for feedback, or run round_two() in Cell 10 for %d more "
              "runs on the same ten batches." % ROUND2_RUNS)
    elif left:
        print("%d scored run%s left." % (left, "" if left == 1 else "s"))
    return {"reports": reports, "card": card}


def _eligible_for_round_two():
    """Round 2 opens only after four runs with no medal at all (problem 15)."""
    return (_STATE["round"] == 1
            and _STATE["runs"] >= MAX_RUNS
            and not any(c.get("medal") for c in _STATE["cards"]))


def round_two():
    """Open round 2: three more scored runs on the same ten batches."""
    _load_state()
    if _STATE["round"] != 1 or _STATE["runs"] < MAX_RUNS:
        print("Round 2 opens after all %d scored runs of round 1 are used."
              % MAX_RUNS)
        return
    if any(c.get("medal") for c in _STATE["cards"]):
        print("Round 2 is for four runs with no medal. You have a medal already, "
              "so round 1 is your round. Run Cell 9 and turn in your best card.")
        return
    _STATE["round"] = 2
    _STATE["runs"] = 0
    _save_state()
    print("Round 2 is open: %d more scored runs on the same ten batches. Every "
          "card from here says Round 2." % ROUND2_RUNS)


def show_card():
    """Your best card, the rule that made it, and a fresh download of the PNG."""
    _load_state()
    best = _chosen_card()
    if best is None:
        print("No score card yet. Run Cell 7 once first.")
        return None
    print("Your best card is round %d, scored run %d." % (best["round"],
                                                          best["run"]))
    print("  Highest medal first, then grams per dollar. Medal: %s. Code: %s."
          % (best["medal"] or "no medal yet", best["code"]))
    if best["rule_src"].strip():
        print()
        print("This is the whole of the Cell 2 that made it. Copy it back into "
              "Cell 2 and play Cell 2, so the notebook you turn in holds the rule "
              "on the card.")
        print("-" * 68)
        print(best["rule_src"].rstrip())
        print("-" * 68)
        if not best.get("src_ok", True):
            print("Careful: those lines do not run on their own. Your rule uses a "
                  "name set in another cell. Find that line, move it into Cell 2 "
                  "above def my_rule, and play Cell 2.")
    print()
    _draw_card(best)
    _download(best)
    print("Open the file and check the round, the run and the code against the "
          "three lines above before you upload it.")
    return best


def restore_card(rule, round=None, run=None, code="", you=""):
    """Put a card you already earned back, from the rule and the code on its PNG.

    For a session that could not save to Drive. It costs no scored run: the bench
    replays your rule on the same ten batches and accepts the card only if the
    code comes out the same as the one printed on your PNG (problem 4).
    """
    _load_state()
    rnd, run_no = round, run
    if rnd is None or run_no is None or not str(code).strip():
        print("Give all three, off the card's own top line and its corner:")
        print('  card = restore_card(my_rule, round=1, run=2, code="QE-XXXX-XXX")')
        return None
    want = str(code).strip().upper()
    if not re.match(r"^QE-[0-9A-F]{4}-[0-9A-F]{3}$", want):
        # the line ships with the example code in it, so running Cell 12
        # untouched lands here instead of looking like a failed restore
        print("Cell 12 still has the example in it, so nothing was restored and "
              "no scored run was used.")
        print("  Put the three things printed on the PNG you kept into this line:")
        print('    card = restore_card(my_rule, round=1, run=1, code="QE-EC39-CA0")')
        print("  The round and the scored run are on the card's top line; the code "
              "is on its right-hand side.")
        print("  Put Cell 2 back to the rule that earned that card first, and play "
              "Cell 2.")
        return None
    try:
        rnd, run_no = int(rnd), int(run_no)
    except (TypeError, ValueError):
        print("The round and the run are whole numbers, printed at the top of the "
              "card: \"Round 1, scored run 2\".")
        return None
    try:
        reads = reads_of(rule)
        reports = _ten(rule)
    except _BadValue as err:
        for line in _bad_value_lines(err):
            print(line)
        return None
    except _RuleError as err:
        for line in _error_lines(err):
            print(line)
        return None
    per = [r["score"] for r in reports]
    total_g = sum(r["enzyme_g"] for r in reports)
    total_c = sum(r["cost"] for r in reports)
    total_score = total_g / total_c
    plant = _plant_numbers()
    medal = _medal(total_score, total_g / 1000.0, per, plant["per"])
    got = _code(medal or "NONE", per, rnd, run_no)
    if got != want:
        print("The bench did not put that card back, and no scored run was used.")
        print("  The card says %s. This rule, as round %d scored run %d, comes out "
              "as %s." % (want, rnd, run_no, got))
        print("Check the round and the run on the card, and that Cell 2 holds the "
              "rule that earned it. One changed number makes a different code.")
        return None
    for c in _STATE["cards"]:
        if c["round"] == rnd and c["run"] == run_no and c["code"] == want:
            print("That card is already here, and Cell 2 is the rule that made it. "
                  "Run Cell 9.")
            return c
    rule_src = _rule_source(rule)
    shown, fname = _first_name(you)
    card = {"name": shown, "file": fname, "round": rnd, "run": run_no,
            "src_ok": _src_runs(rule_src),
            "per": per, "hours": [r["hours"] for r in reports],
            "kg": [r["enzyme_kg"] for r in reports],
            "cost": [r["cost"] for r in reports],
            "total_g": total_g, "total_c": total_c, "total_score": total_score,
            "shape": _shape(reports[0], 0),
            "medal": medal, "code": got, "reads": reads, "rule_src": rule_src}
    _STATE["cards"].append(card)
    fingerprint = hashlib.sha256(
        json.dumps([r["decisions"] for r in reports]).encode()).hexdigest()
    if fingerprint not in _STATE["seen"]:
        _STATE["seen"].append(fingerprint)
    if rnd > _STATE["round"]:
        _STATE["round"] = rnd
        _STATE["runs"] = 0
    if rnd == _STATE["round"]:
        _STATE["runs"] = max(_STATE["runs"], run_no)
    _save_state()
    for r in reports:
        r["round"], r["run"] = rnd, run_no
    _LAST["reports"], _LAST["card"] = reports, card
    print("Card restored: round %d, scored run %d, code %s. No scored run was "
          "used." % (rnd, run_no, got))
    print("Scored runs used: %d of %d, round %d."
          % (_STATE["runs"], MAX_RUNS if _STATE["round"] == 1 else ROUND2_RUNS,
             _STATE["round"]))
    print("Cell 9 and Cell 8 work again. Turn in the PNG you kept, not this "
          "redraw, unless you passed your own name in as well.")
    print("The count above is only as right as what you have put back. Restore "
          "every card you kept, oldest first, including your newest one, before "
          "you spend another try.")
    _draw_card(card)
    return card


def runs_left():
    _load_state()
    limit = MAX_RUNS if _STATE["round"] == 1 else ROUND2_RUNS
    return max(0, limit - _STATE["runs"])


def _shape(report, index):
    """Batch 1's feed line, and the taped table's on the same batch.
    It is what goes on the score card: two shapes anybody can read."""
    try:
        plant = _run(plant_rule, _SHEET[index], index, plant=True)
    except Exception:                                           # noqa: BLE001
        return None
    tr, pt = report["traces"], plant["traces"]
    return {"t": list(tr["t"]), "feed": list(tr["feed"][:len(tr["t"])]),
            "pt": list(pt["t"]), "pfeed": list(pt["feed"][:len(pt["t"])])}


def _draw_card(card, path=None, mask=False):
    """mask=True draws the card with every one of the student's own numbers
    replaced by ??. STAFF ONLY: it is how the mission videos show a card
    without showing anyone's answers. Nothing a student runs passes it."""
    import matplotlib.pyplot as plt

    def q(s, w=None):
        if not mask:
            return s
        return "??" if w is None else "??".rjust(w)
    plant = _plant_numbers()
    fig = plt.figure(figsize=(8.4, 8.8), dpi=150)
    fig.patch.set_facecolor("#f4f5f3")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0.03, 0.016), 0.94, 0.958, fill=False,
                               ec="#2f3b45", lw=2.0))
    ax.text(0.5, 0.935, "QUILLON ENZYMES  ·  TANK 2  ·  BATCH REPORT",
            ha="center", fontsize=13, color="#2f3b45", family="monospace")
    ax.text(0.5, 0.900, q("Engineer: %s          Round %d, scored run %d"
                          % (card["name"], card["round"], card["run"]),
                          42),
            ha="center", fontsize=10, color="#44525e", family="monospace")
    ax.text(0.5, 0.872, "ten batches - about a month on this tank",
            ha="center", fontsize=9, color="#7b8893", family="monospace")

    # ---- the headline, and the one picture anybody can read ----------------
    gain = card["total_score"] / plant["total"] - 1.0
    made = card["total_g"] / 1000.0 >= SILVER_KG
    beat = card["total_score"] > plant["total"]
    if made:
        head = "MARTA'S LINE IN TILBURG RAN ALL MONTH."
        sub = "Nobody on it was sent home this time."
        hcol = "#2f5b2a"
    elif beat:
        head = "YOU BEAT QUILLON'S OLD FEEDING CHART."
        sub = "Marta's line still ran short: %d kg promised, %.1f sent." \
              % (int(SILVER_KG), card["total_g"] / 1000.0)
        hcol = "#8a6a00"
    else:
        head = "MARTA'S LINE RAN OUT BEFORE THE END OF THE MONTH."
        sub = "Quillon promised %d kg. You sent %.1f." \
            % (int(SILVER_KG), card["total_g"] / 1000.0)
        hcol = "#8a4b1f"
    if mask:
        head = "YOUR HEADLINE DEPENDS ON YOUR OWN TEN BATCHES."
        sub = "This card is blanked out. Yours will have your numbers on it."
        hcol = "#5c6974"

    sh = card.get("shape")
    pa = fig.add_axes([0.085, 0.620, 0.56, 0.195])
    if sh and not mask:
        pa.step(sh["pt"], sh["pfeed"], where="post", color="#9aa7b1", lw=1.6)
        pa.step(sh["t"], sh["feed"], where="post", color="#b26a00", lw=2.1)
        pa.set_xlim(0, max(max(sh["t"]), max(sh["pt"])))
        pa.set_ylim(0, max(4.0, max(max(sh["feed"]), max(sh["pfeed"])) * 1.15))
        for s in ("top", "right"):
            pa.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            pa.spines[s].set_color("#b9c2c9")
        pa.tick_params(labelsize=7, colors="#8d99a2", length=2)
        pa.set_xlabel("hours", fontsize=7, color="#8d99a2", labelpad=1)
        pa.set_ylabel("feed, litres an hour", fontsize=7, color="#8d99a2", labelpad=2)
    else:
        pa.set_xticks([]); pa.set_yticks([])
        for s in pa.spines.values():
            s.set_color("#b9c2c9")
        pa.text(0.5, 0.5, "your own feed line goes here", ha="center", va="center",
                fontsize=9, color="#b9c2c9", family="monospace",
                transform=pa.transAxes)
    ax.text(0.085, 0.838, "HOW YOUR RULE FED BATCH 1", fontsize=9.5,
            family="monospace", color="#44525e", weight="bold")
    ax.text(0.385, 0.838, "your rule", fontsize=9.5, family="monospace",
            color="#b26a00", weight="bold")
    ax.text(0.495, 0.838, "the taped chart", fontsize=9.5, family="monospace",
            color="#8d99a2")

    # the right column, beside the picture: the headline and the medal
    medal = card["medal"] or "NO MEDAL YET"
    colour = {"GOLD": "#8a6a00", "SILVER": "#5d6b74", "BRONZE": "#8a4b1f"}.get(
        card["medal"], "#6b6b6b")
    ax.text(0.955, 0.800, q(medal, 4), fontsize=25, family="monospace",
            color=colour if not mask else "#9aa7b1", weight="bold", ha="right")
    ax.text(0.955, 0.765, "PROVISIONAL", fontsize=8.5, family="monospace",
            color="#8d99a2", ha="right")
    ax.text(0.955, 0.745, "a reviewer reads your notebook", fontsize=8.5,
            family="monospace", color="#8d99a2", ha="right")
    ax.text(0.955, 0.705, "code: %s" % q(card["code"], 11), fontsize=10,
            family="monospace", color="#2f3b45", ha="right")
    ax.text(0.955, 0.676, "read: %s" % q(
        ", ".join(READING_NAMES.get(k, k) for k in card.get("reads", []))
        or "no reading"), fontsize=8, family="monospace", color="#8d99a2",
        ha="right")

    ax.text(0.085, 0.575, head, fontsize=13, family="monospace",
            color=hcol, weight="bold")
    ax.text(0.085, 0.549, sub, fontsize=10, family="monospace", color="#5c6974")
    ax.text(0.085, 0.523, "%s wrote the rule that feeds this tank. It runs on "
                          "its own, every 6 minutes," % q(card["name"]),
            fontsize=9, family="monospace", color="#2f3b45")
    ax.text(0.085, 0.503, "for a whole batch, with nobody watching.",
            fontsize=9, family="monospace", color="#2f3b45")

    # ---- the ten batches ----------------------------------------------------
    y = 0.470
    ax.text(0.10, y, "Batch", fontsize=9.5, family="monospace", color="#44525e")
    ax.text(0.28, y, "Hours", fontsize=9.5, family="monospace", color="#44525e")
    ax.text(0.44, y, "Enzyme", fontsize=9.5, family="monospace", color="#44525e")
    ax.text(0.62, y, "Cost", fontsize=9.5, family="monospace", color="#44525e")
    ax.text(0.80, y, "Grams per $", fontsize=9.5, family="monospace", color="#44525e")
    ax.plot([0.09, 0.93], [y - 0.010, y - 0.010], color="#9aa7b1", lw=0.8)
    for i in range(10):
        yy = y - 0.032 - i * 0.027
        ax.text(0.11, yy, q("%2d" % (i + 1), 2), fontsize=9.5, family="monospace")
        ax.text(0.28, yy, q("%5.1f" % card["hours"][i], 5), fontsize=9.5,
                family="monospace")
        ax.text(0.44, yy, q("%5.1f kg" % card["kg"][i], 8), fontsize=9.5,
                family="monospace")
        ax.text(0.62, yy, q("$%s" % format(int(round(card["cost"][i])), ","), 7),
                fontsize=9.5, family="monospace")
        ax.text(0.82, yy, q("%.4f" % card["per"][i], 6), fontsize=9.5,
                family="monospace")

    yy = 0.158
    ax.plot([0.09, 0.93], [yy + 0.020, yy + 0.020], color="#9aa7b1", lw=0.8)
    ax.text(0.11, yy, "Your tank:", fontsize=10.5, family="monospace",
            color="#2f3b45")
    ax.text(0.34, yy, q("%.1f kg of enzyme" % (card["total_g"] / 1000.0), 16),
            fontsize=10.5, family="monospace")
    ax.text(0.62, yy, q("$%s" % format(int(round(card["total_c"])), ","), 8),
            fontsize=10.5, family="monospace")
    ax.text(0.82, yy, q("%.4f" % card["total_score"], 6), fontsize=10.5,
            family="monospace")
    # the taped chart's own ten-batch figures are masked too: they are the bar
    # every student is measured against, and no video shows them (problem 7)
    ax.text(0.11, yy - 0.030, "The taped chart:", fontsize=10.5, family="monospace",
            color="#2f3b45")
    ax.text(0.34, yy - 0.030, q("%.1f kg of enzyme" % (plant["grams"] / 1000.0),
                                16), fontsize=10.5, family="monospace")
    ax.text(0.62, yy - 0.030, q("$%s" % format(int(round(
        plant["grams"] / plant["total"])), ","), 8), fontsize=10.5,
        family="monospace")
    ax.text(0.82, yy - 0.030, q("%.4f" % plant["total"], 6), fontsize=10.5,
            family="monospace")

    word = "more" if gain >= 0 else "less"
    ax.text(0.11, 0.085, q("Your rule made %.0f%% %s enzyme for every dollar "
                           "than the taped chart did." % (abs(100 * gain), word),
                           58), fontsize=10, family="monospace", color="#2f3b45")
    worst = min(card["per"]) / card["total_score"] if card["total_score"] else 0
    side = "under half" if worst < GOLD_WORST else "at or over half"
    ax.text(0.11, 0.063, q("Your worst batch made %.0f%% of your overall rate - "
                           "%s." % (100 * worst, side), 52), fontsize=10,
            family="monospace",
            color="#2f5b2a" if worst >= GOLD_WORST else "#8a4b1f")
    ax.text(0.11, 0.041, "Your overall rate is grams of enzyme divided by "
                         "dollars, across all ten batches together.",
            fontsize=8.5, family="monospace", color="#8d99a2")
    ax.text(0.11, 0.025, "Quillon Enzymes · Tank 2 · Starter School",
            fontsize=8, family="monospace", color="#8d99a2")
    out = path or _card_file(card)
    fig.savefig(out, facecolor=fig.get_facecolor())
    try:
        import matplotlib.pyplot as _plt
        _plt.show()
    except Exception:
        pass
    card["path"] = out
    return out


def _download(card):
    path = card.get("path")
    if not path:
        return
    name = os.path.basename(path)
    try:
        from google.colab import files
        files.download(path)
        print("Your card downloaded as %s. Open it from your browser's "
              "downloads." % name)
    except Exception:
        print("Your card is saved as %s in this notebook's files. If it did not "
              "download, open the folder icon on the left edge of the notebook, "
              "find it, and choose Download beside it." % name)


def ready():
    _load_state()
    limit = MAX_RUNS if _STATE["round"] == 1 else ROUND2_RUNS
    print("Tank Bench ready. Quillon Enzymes, Tank 2.")
    print("Practice batches: practice-1, practice-2, practice-3 (run them as often "
          "as you like).")
    print("Scored runs used: %d of %d, round %d." %
          (_STATE["runs"], limit, _STATE["round"]))
    if _STATE["saving"]:
        print("Your scored runs are saved in your own Google Drive, so they belong "
              "to your Google account. Another copy of this notebook shares the "
              "same four runs.")
    else:
        print("The bench cannot save your attempts to Drive this session. Keep "
              "your own count, and keep every card it downloads, each one with the "
              "Cell 2 rule that made it. Cell 12 puts a card back from those two.")
