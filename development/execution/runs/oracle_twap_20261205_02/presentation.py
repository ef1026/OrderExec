"""Presentation-only figure QA fix; frozen experiment artifacts stay unchanged."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
data = json.loads((out/"outcome.json").read_text())["candidates"]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
names = [f"{r['symbol']}/{r['scheme']}" for r in data]
fields = ["evaluation_saving_bps", "evaluation_cvar_delta_bps", "evaluation_completion_delta"]
titles = ["Mean cost saving (bp)\nHigher is better", "CVaR95: Oracle - TWAP (bp)\nLower is better", "Completion: Oracle - TWAP (pp)\nHigher is better"]
for ax, field, title in zip(axes, fields, titles):
    vals = [r[field]*(100 if "completion" in field else 1) for r in data]
    ax.bar(names, vals, color=["#4472c4", "#6c94d7", "#dd8452", "#e6a780"])
    ax.axhline(0, color="black", lw=.8)
    ax.set_title(title, fontsize=11, pad=12)
    low, high = min(0, min(vals)), max(0, max(vals))
    span = max(high-low, .001)
    ax.set_ylim(low-.22*span, high+.22*span)
    ax.spines[["top", "right"]].set_visible(False)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:+.3f}", (i, v), xytext=(0, 6 if v >= 0 else -14),
                    textcoords="offset points", ha="center", fontsize=10)
dest = out/"presentation"
dest.mkdir(exist_ok=True)
fig.savefig(dest/"selected_quality.png", dpi=180)
plt.close(fig)
