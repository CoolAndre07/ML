from pathlib import Path
import json

root = Path("/content/drive/MyDrive/QQQ")
results = {}
for dataset in ("stackoverflow", "taxi", "reddit_askscience_comments"):
    files = sorted((root / dataset).glob("marked_run_*/test_results.json"), key=lambda p: p.stat().st_mtime)
    if files:
        results[dataset] = json.loads(files[-1].read_text(encoding="utf-8"))
    else:
        print(f"{dataset}: no saved test_results.json yet")

print("=== Conditional time NLL (nats/event) ===")
for name, result in results.items():
    if result.get("time_nll_valid", False):
        print(f"{name}: joint={result['joint_time_nll_nats_per_event']:.4f}; time-only={result['time_only_nll_nats_per_event']:.4f}; reduction={result['time_nll_reduction_pct']:.2f}%; per-dataset pass={result['criterion1_pass_on_dataset']}")
    elif "time_nll_valid" in result:
        print(f"{name}: INVALID / NOT EVALUABLE; {result.get('time_nll_invalid_reason', 'unknown reason')}")
    else:
        print(f"{name}: no valid time-NLL result")

valid_nll = [name for name, result in results.items() if result.get("time_nll_valid", False)]
passing_nll = [name for name in valid_nll if results[name]["criterion1_pass_on_dataset"]]
if len(valid_nll) < 2:
    print(f"Criterion 1: NOT EVALUATED; only {len(valid_nll)}/3 datasets have a valid NLL estimate.")
elif len(passing_nll) >= 2:
    print(f"Criterion 1 (>=10% reduction on >=2/3 datasets): SUPPORTED ({len(passing_nll)}/3 pass)")
else:
    print(f"Criterion 1: NOT SUPPORTED ({len(passing_nll)}/3 valid datasets pass)")

labeled = [name for name in ("stackoverflow", "taxi") if name in results and "joint_mark_accuracy" in results[name]]
print("\n=== Criterion 2: event-type accuracy ===")
if len(labeled) < 2:
    print("NOT FULLY EVALUATED: need StackOverflow and Taxi results.")
else:
    for name in labeled:
        r = results[name]
        print(f"{name}: joint={r['joint_mark_accuracy']:.4f}; history={r['history_accuracy_same_targets']:.4f}; pass={r['criterion2_pass']}")
    print("Across labeled datasets:", "SUPPORTED" if all(results[name]["criterion2_pass"] for name in labeled) else "NOT SUPPORTED")
print("Reddit-C has no event-type labels and is excluded from criterion 2.")
