import json
import sys
from pathlib import Path

log, output = map(Path, sys.argv[1:])
_, separator, best = log.read_text().rpartition("Best results w.r.t val_ce_f1:")
if not separator:
    raise SystemExit(f"Missing best-epoch results in {log}")
results = {}
for line in best.splitlines():
    name, separator, value = line.strip().partition(":")
    name = name.strip()
    if separator and (name == "epoch" or name.startswith(("val_", "test_"))):
        results[name] = int(value) if name == "epoch" else float(value)
if "epoch" not in results or "test_ce_f1" not in results:
    raise SystemExit(f"Incomplete best-epoch results in {log}")
output.write_text(json.dumps(results, indent=2) + "\n")
