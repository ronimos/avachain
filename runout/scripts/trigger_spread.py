"""
trigger_spread.py
=================

The spread of P(reach road) across trigger locations: an uncertainty band
for the weighted probability (Ron, 2026-12-02).

The weighted P(reach road) mixes every trigger the release model ranked (or
every explosive-control shot). Here P is computed per trigger, from that
trigger's own scenarios, and the band is the trigger-weighted mean ± one
trigger-weighted standard deviation, clipped to [0, 1]. The weighted mean of
the per-trigger values is the published weighted P, so the band brackets the
headline number. It says how much the answer depends on where the slope
releases, not how good the model is.

Runs map back to scenarios through the release view the runout read (the
horizon manifest's `source` is its scenarios/ folder):
  - summary.csv: every published scenario's trigger_cluster and weight;
  - merged_scenarios.json (only where runs were merged, avachain
    runout_step.merge_view): run -> the scenarios it stands for. A
    near-identical group runs twice, each run listing the whole group, so a
    scenario's outcome is the mean over the runs that list it, which is the
    half-weight split the stack uses.

Model sets: a trigger's weight is the sum of its scenarios' weights, and its
P is its reached weight over that sum (conditional on release, like the
headline P). Shot sets (absolute weights, `ensemble_weight_total`): every
shot in the release metadata's shot_outcomes holds total/N, and its P is
its reached weight over total/N; a shot with no scenarios has P = 0, since
it does not release (per shot fired, like the headline P).
"""

import json
import logging
import math
from pathlib import Path

import pandas as pd


def _scenario_table(view):
    # scenario_id -> (trigger, weight) from the release view's summary.csv
    s = pd.read_csv(view / 'summary.csv')
    return {r.scenario_id: (int(r.trigger_cluster), float(r.weight))
            for r in s.itertuples()}


def trigger_spread(run_df, view, shot_outcomes=None, weight_total=None):
    # Per-trigger P(reach road) and the trigger-weighted band
    # @param run_df: DataFrame of the runs (scenarios_summary.csv): scenario_id,
    #                reached_road
    # @param view: Path to the release view folder (holds summary.csv)
    # @param shot_outcomes: release metadata's shot_outcomes (shot sets), or None
    # @param weight_total: the set's ensemble_weight_total (shot sets), or None
    # @returns: dict, or None when there is nothing to spread (fewer than
    #           two triggers, or the inputs are missing)
    view = Path(view)
    if run_df is None or run_df.empty or not (view / 'summary.csv').exists():
        return None
    table = _scenario_table(view)
    reached = {r.scenario_id: bool(r.reached_road) for r in run_df.itertuples()}
    mpath = view / 'merged_scenarios.json'
    merged = json.loads(mpath.read_text()) if mpath.exists() else {}
    stands_for = {}                 # scenario -> runs that stand for it
    for run in reached:
        for sid in merged.get(run, [run]):
            stands_for.setdefault(sid, []).append(run)

    num, wsum = {}, {}
    for sid, (trig, w) in table.items():
        runs = stands_for.get(sid)
        if not runs:                # its run failed or is missing
            continue
        r = sum(reached[x] for x in runs) / len(runs)
        num[trig] = num.get(trig, 0.0) + w * r
        wsum[trig] = wsum.get(trig, 0.0) + w

    if weight_total and shot_outcomes:
        shots = [int(c) for c in shot_outcomes]
        share = float(weight_total) / len(shots)
        per = {t: {'p': num.get(t, 0.0) / share, 'weight': 1.0 / len(shots)}
               for t in shots}
    else:
        tot = math.fsum(wsum.values())
        if tot <= 0:
            return None
        per = {t: {'p': num[t] / wsum[t], 'weight': wsum[t] / tot}
               for t in wsum if wsum[t] > 0}
    if len(per) < 2:
        return None

    mean = math.fsum(v['weight'] * v['p'] for v in per.values())
    sd = math.sqrt(math.fsum(v['weight'] * (v['p'] - mean) ** 2 for v in per.values()))
    ps = [v['p'] for v in per.values()]
    return {
        'n_triggers': len(per),
        'mean': round(mean, 4),
        'sd': round(sd, 4),
        'band': [round(max(0.0, mean - sd), 4), round(min(1.0, mean + sd), 4)],
        'min': round(min(ps), 4),
        'max': round(max(ps), 4),
        'per_trigger': {str(t): {'p': round(v['p'], 4), 'weight': round(v['weight'], 4)}
                        for t, v in sorted(per.items())},
    }


def horizon_spread(hz):
    # trigger_spread for one horizon from load_cycle; None on any problem
    # (the band is a report extra: it never stops a report)
    # @param hz: horizon dict (manifest, df)
    # @returns: dict or None
    try:
        src = hz['manifest'].get('source')
        if not src:
            return None
        rel = hz['manifest'].get('release') or {}
        df = hz['df']
        total = None
        if 'ensemble_weight_total' in df.columns:
            t = pd.to_numeric(df['ensemble_weight_total'], errors='coerce').max()
            total = float(t) if pd.notna(t) and t > 0 else None
        return trigger_spread(df, Path(src).parent,
                              shot_outcomes=rel.get('shot_outcomes'),
                              weight_total=total)
    except Exception as e:                                  # noqa: BLE001
        logging.warning(f"trigger spread skipped for {hz.get('label')}: {e}")
        return None
