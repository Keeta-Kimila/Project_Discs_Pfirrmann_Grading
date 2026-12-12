"""A0: checks that the evaluation code scores known cases correctly (EXPERIMENTS.md Part A).

Every case starts from a real SPIDER reference mask and applies one known edit.
If any check fails, no run results can be trusted.
"""
import numpy as np
import pandas as pd

from .instances import cc_instances, renumber
from .data import semantic
from .metrics import evaluate_series


def _vert(df):
    return df[df.cls == "vertebra"].set_index("index")


def run_selftest(ref, spacing, series=""):
    """ref: original-grid instance map (L, S, P). Returns a DataFrame of named checks with pass/fail."""
    checks = []
    def check(case, name, ok, detail=""):
        checks.append({"series": series, "case": case, "check": name, "pass": bool(ok), "detail": detail})

    vids = sorted(int(i) for i in np.unique(ref) if 1 <= i <= 99)
    if len(vids) < 4:
        check("setup", "at least 4 vertebrae", False, f"{len(vids)}")
        return pd.DataFrame(checks)

    # 1. identity: prediction = reference
    df, s = evaluate_series(ref, ref, spacing, series)
    check("identity", "all instances correct", (df.outcome == "correct").all(), df.outcome.value_counts().to_dict())
    check("identity", "strict + VerSe id-rate 100%", df.strict_ok.all() and df.verse_ok.all())
    check("identity", "no extras, shift 0", s["vertebra_n_extra"] == 0 and s["disc_n_extra"] == 0
          and s["series_shift"] == 0 and s["shift_cause"] == "none")

    # 2. pipeline on the reference semantic map: what B0's connected components would do with a *perfect* network
    sem = semantic(ref)
    df2, s2 = evaluate_series(ref, cc_instances(sem, spacing), spacing, series)
    v2 = df2[df2.cls == "vertebra"].outcome.value_counts().to_dict()
    check("perfect-semantic+CC", "vertebrae all correct (no touching vertebrae in the reference)",
          (df2[df2.cls == "vertebra"].outcome == "correct").all(), v2)
    check("perfect-semantic+CC", "discs all correct", (df2[df2.cls == "disc"].outcome == "correct").all(),
          df2[df2.cls == "disc"].outcome.value_counts().to_dict())

    # 3. merge vertebra 3 into vertebra 2
    p = ref.copy(); p[p == vids[2]] = vids[1]
    df3, s3 = evaluate_series(ref, renumber(p), spacing, series)
    v = _vert(df3)
    check("merge v2+v3", "both flagged merged", (v.loc[[2, 3], "outcome"] == "merged").all(), v.outcome.to_dict())
    check("merge v2+v3", "others correct", (v.drop([2, 3]).outcome == "correct").all())
    check("merge v2+v3", "vertebrae above shift by -1", (v.loc[v.index > 3, "shift"] == -1).all(),
          v["shift"].to_dict())
    check("merge v2+v3", "cause = merged at onset", s3["shift_cause"] == "merged", s3["shift_cause"])

    # 4. split vertebra 2 into an upper and a lower half
    p = ref.copy().astype(np.int32)
    m = p == vids[1]
    s_idx = np.nonzero(m)[1]
    p[m & (np.indices(p.shape)[1] > np.median(s_idx))] = 98
    df4, s4 = evaluate_series(ref, renumber(p), spacing, series)
    v = _vert(df4)
    check("split v2", "flagged split", v.loc[2, "outcome"] == "split", v.outcome.to_dict())
    check("split v2", "v1 correct", v.loc[1, "outcome"] == "correct")
    check("split v2", "an extra fragment index shifts vertebrae above by +1", (v.loc[v.index > 2, "shift"] == 1).all(),
          v["shift"].to_dict())

    # 5. delete the lowest vertebra
    p = ref.copy(); p[p == vids[0]] = 0
    df5, s5 = evaluate_series(ref, renumber(p), spacing, series)
    v = _vert(df5)
    check("delete v1", "v1 missed", v.loc[1, "outcome"] == "missed", v.outcome.to_dict())
    check("delete v1", "shift -1 above, cause missed", (v.loc[v.index > 1, "shift"] == -1).all()
          and s5["shift_cause"] == "missed", (v["shift"].to_dict(), s5["shift_cause"]))

    # 6. add a sacrum-like blob below vertebra 1 (a copy of v1 moved down by its own height)
    p = ref.copy().astype(np.int32)
    m = p == vids[0]
    h = int(np.ptp(np.nonzero(m)[1])) + 3
    blob = np.zeros_like(m); blob[:, : m.shape[1] - h] = m[:, h:]
    p[blob & (p == 0)] = 97
    df6, s6 = evaluate_series(ref, renumber(p), spacing, series)
    v = _vert(df6)
    check("extra S1 blob", "all reference vertebrae still correct", (v.outcome == "correct").all(), v.outcome.to_dict())
    check("extra S1 blob", "every index shifts +1, cause extra_bottom",
          (v["shift"] == 1).all() and s6["shift_cause"] == "extra_bottom", (v["shift"].to_dict(), s6["shift_cause"]))
    check("extra S1 blob", "strict id-rate 0, VerSe id-rate 0", (~v.strict_ok).all() and (~v.verse_ok).all())

    return pd.DataFrame(checks)
