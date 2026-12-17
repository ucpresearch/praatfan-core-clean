"""s67: from s50 supports: hi - k and lo - k per setting (k = floor(c)), next to hw, P, M, to guess the buffer end."""
import numpy as np, json
for r in json.load(open("s50_out.json")):
    if r["ppw"] in (0.5,): continue
    c = np.array(r["times"]) * r["sr"] - 0.5; k = np.floor(c).astype(int); P = r["sr"] / r["F"]; ppw = r["ppw"]
    hw = (ppw + 1) / 2 * P; M = 2 * int(ppw * P // 2) - 2
    hik = sorted(set((np.array(r["hi"]) - k).tolist())); lok = sorted(set((np.array(r["lo"]) - k).tolist()))
    hl = sorted(set((np.array(r["hi"]) - np.array(r["lo"]) + 1).tolist()))
    print(f"sr {r['sr']} F {r['F']} ts {r['ts']} ppw {ppw}: hw {hw:.3f} P {P:.3f} M {M} | hi-k {hik} lo-k {lok} len {hl} | floor(hw) {int(hw)} M+floor(P)-floor(hw) {M+int(P)-int(hw)} M/2+floor(P/2)*... {M//2 + int(P)//2}")
