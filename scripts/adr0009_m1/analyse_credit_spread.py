import numpy as np, json, sys
D = "data/pvis_old_vs_new_v1/credit_ranges/"
out = {}
for arm in ("eng_new", "m1_std"):
    z = np.load(D + arm + ".npz")
    for win, (lo, hi) in (("gen1-3", (10, 240)), ("gen10", (721, 800))):
        acc = {k: [] for k in ("sd_lx", "sd_lX", "bx", "bX", "r2x", "r2X", "sd_c", "corr_xX")}
        for k in (k for k in z.files if k != "cols"):
            if win == "gen10" and False: pass
            Z = z[k]
            for tt in np.unique(Z[:, 0]):
                if not (lo <= tt <= hi): continue
                S = Z[Z[:, 0] == tt]
                c, lx, lX = S[:, 1], np.log(S[:, 2]), np.log(S[:, 3])
                if c.std() < 0.05: continue
                acc["sd_lx"].append(lx.std()); acc["sd_lX"].append(lX.std()); acc["sd_c"].append(c.std())
                bx = np.polyfit(c, lx, 1)[0]; bX = np.polyfit(c, lX, 1)[0]
                acc["bx"].append(bx); acc["bX"].append(bX)
                acc["r2x"].append(np.corrcoef(c, lx)[0, 1] ** 2); acc["r2X"].append(np.corrcoef(c, lX)[0, 1] ** 2)
                acc["corr_xX"].append(np.corrcoef(lx, lX)[0, 1])
        m = {k: float(np.mean(v)) for k, v in acc.items()}
        bx, bX, sx, sX = m["bx"], m["bX"], m["sd_lx"], m["sd_lX"]
        m["c_neutral"] = -bX / (bx - bX)
        m["c_neutral_if_equal_spread"] = -(bX / sX) / (bx / sx - bX / sX)
        m["output_share_of_ranking_for_c05_judge"] = 0.25 * sx**2 / (0.25 * sx**2 + 0.25 * sX**2)
        m["n_snapshots"] = len(acc["bx"])
        out[f"{arm}|{win}"] = m
        print(arm, win, {k: round(v, 3) for k, v in m.items()})
json.dump(out, open(D + "spread_summary.json", "w"), indent=1)
