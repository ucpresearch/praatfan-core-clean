"""s05: list frames where lo != floor(c-P) or hi != floor(c)+floor(P) in s03 data."""
import numpy as np, json
for rec in json.load(open("s03_out.json")):
    c = np.array(rec["times"]) * rec["sr"] - 0.5; P = rec["sr"] / rec["F"]
    for i in range(len(c)):
        plo = np.floor(c[i] - P); phi = np.floor(c[i]) + np.floor(P)
        if plo != rec["lo"][i] or phi != rec["hi"][i]:
            print(rec["sr"], rec["F"], rec["ts"], rec["ceiling"], "c", repr(c[i]), "P", P, "c-P", repr(c[i] - P), "lo", rec["lo"][i], "pred", plo, "hi", rec["hi"][i], "pred", phi,
                  "per-seed lo", [l[i] for l in rec["lo_all"]])
