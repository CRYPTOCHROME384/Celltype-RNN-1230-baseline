#!/usr/bin/env python
'''
python debug.py --npz /home/jingyi.xu/ALM/results/stage1/kd95/psth_20220823_205730.0.npz --go_only

'''
import argparse
import numpy as np


def _find_cond_idx(cond_names, target):
    target = target.lower()
    for i, n in enumerate(cond_names):
        if str(n).lower() == target:
            return i
    raise ValueError(f"Condition '{target}' not found in cond_names: {cond_names}")


def _summarize_one(name, t, lickL, lickR, rew, go_only=True):
    if go_only:
        m = (t >= 0)
        tag = "post-go"
    else:
        m = slice(None)
        tag = "all"

    # peak and mean in post-go window
    peakL = float(np.max(lickL[m]))
    peakR = float(np.max(lickR[m]))
    meanL = float(np.mean(lickL[m]))
    meanR = float(np.mean(lickR[m]))
    peakRew = float(np.max(rew[m]))
    meanRew = float(np.mean(rew[m]))

    # dominance (use peak; mean is also printed)
    dom = "LEFT" if peakL > peakR else ("RIGHT" if peakR > peakL else "TIE")
    ratio = float((peakL + 1e-9) / (peakR + 1e-9))

    print(f"[{name}] ({tag}) "
          f"lick_peak L={peakL:.3f} R={peakR:.3f}  "
          f"lick_mean L={meanL:.3f} R={meanR:.3f}  "
          f"reward_peak={peakRew:.3f} reward_mean={meanRew:.3f}  "
          f"dominant={dom}  peak(L/R)={ratio:.3f}")

    return dom, peakL, peakR, peakRew


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="stage1 psth npz (updated with lick/reward fields)")
    ap.add_argument("--go_only", action="store_true", help="Only evaluate t_rel_go_sec>=0 window (recommended)")
    ap.add_argument("--min_reward_peak", type=float, default=0.2,
                    help="Minimum expected reward peak (heuristic) to call it 'present'")
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=True)

    # required fields
    cond_names = z["cond_names"].tolist()
    t = np.asarray(z["t_rel_go_sec"], float)
    lickL_all = np.asarray(z["lick_rate_left"], float)    # [C,T]
    lickR_all = np.asarray(z["lick_rate_right"], float)   # [C,T]
    rew_all = np.asarray(z["reward_trace"], float)        # [C,T]

    iLC = _find_cond_idx(cond_names, "left_correct")
    iRC = _find_cond_idx(cond_names, "right_correct")

    print(f"[INFO] npz={args.npz}")
    print(f"[INFO] C={len(cond_names)} T={lickL_all.shape[1]}  "
          f"LC idx={iLC}  RC idx={iRC}")
    print(f"[INFO] pre-go reward max = {float(np.max(rew_all[:, t < 0])):.6f}")
    print(f"[INFO] post-go reward max = {float(np.max(rew_all[:, t >= 0])):.6f}")
    print("")

    domLC, lcL, lcR, lcRew = _summarize_one(
        "left_correct", t, lickL_all[iLC], lickR_all[iLC], rew_all[iLC], go_only=args.go_only
    )
    domRC, rcL, rcR, rcRew = _summarize_one(
        "right_correct", t, lickL_all[iRC], lickR_all[iRC], rew_all[iRC], go_only=args.go_only
    )

    print("\n[CHECK] Expected symmetry:")
    print("  - left_correct: LEFT should dominate (lick_left > lick_right), reward should be present")
    print("  - right_correct: RIGHT should dominate (lick_right > lick_left), reward should be present\n")

    ok_LC = (domLC == "LEFT") and (lcRew >= args.min_reward_peak)
    ok_RC = (domRC == "RIGHT") and (rcRew >= args.min_reward_peak)

    if ok_LC and ok_RC:
        print("[OK] LC/RC symmetry looks consistent. No swap likely needed.")
        return

    # Heuristic suggestion: if dominance is flipped (LC looks RIGHT-dominant and RC looks LEFT-dominant),
    # then p1/p2 (or left/right assignment) is likely swapped.
    flipped = (domLC == "RIGHT") and (domRC == "LEFT")
    if flipped:
        print("[WARN] Dominance appears flipped (LC is RIGHT-dominant, RC is LEFT-dominant).")
        print("       This strongly suggests left/right channels are swapped.")
        print("       Recommended action: re-run build_lick_reward_trace.py with --swap_p1_p2 and overwrite npz.")
    else:
        print("[WARN] Symmetry check failed but not a clean flip.")
        if domLC != "LEFT":
            print(f"       LC dominant={domLC} (expected LEFT).")
        if domRC != "RIGHT":
            print(f"       RC dominant={domRC} (expected RIGHT).")
        if lcRew < args.min_reward_peak or rcRew < args.min_reward_peak:
            print("       Reward peak is low in at least one condition; check reward_mode, only_correct, and alignment.")
        print("       Next step: print trial-level lick counts (or inspect licks.npy structure) to confirm mapping.")

if __name__ == "__main__":
    main()