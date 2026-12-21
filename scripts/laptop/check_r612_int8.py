# INT8 check of the r612 rebuilds (build records copied back from the board): each _r612 INT8 engine must have
# the same conv INT8 / total counts as its old twin (same Q/DQ graph), and most conv layers in INT8.
import json, re, sys
from pathlib import Path
d = Path(sys.argv[1]); bad = []; n = 0
for p in sorted(d.glob("*_r612_*.build.json")):
    n += 1
    r = json.loads(p.read_text()); c = r.get("conv_layers") or {}
    old = d / re.sub(r"_r612_", "_", p.name)
    o = json.loads(old.read_text()) if old.exists() else {}
    oc = o.get("conv_layers") or {}
    secs = r.get("build_seconds", r.get("build_s"))
    if p.name.endswith("_int8.build.json"):
        ok = bool(c.get("total")) and c.get("int8", 0) >= 0.5 * c["total"] and (c.get("int8"), c.get("total")) == (oc.get("int8"), oc.get("total"))
    else:
        ok = c.get("total") == oc.get("total") if oc else True
    print(f"{p.name}: conv {c.get('int8')}/{c.get('total')} (old twin {oc.get('int8')}/{oc.get('total')}), "
          f"layers {r.get('n_layers')} (old {o.get('n_layers')}), build {secs} s -> {'ok' if ok else 'CHECK'}")
    bad += [] if ok else [p.name]
print(f"{n} r612 build records, {len(bad)} to check")
sys.exit(1 if bad or n == 0 else 0)
