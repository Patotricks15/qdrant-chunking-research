"""Plot the already recorded pilot accuracy/vector-count tradeoff."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).parent
    result = json.loads((root / "results/summary.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for row in result["rows"]:
        ax.scatter(row["vectors"], row["ndcg10"], s=45)
        name = row["method"]
        offset = (-5, 6) if name == "64_overlap_16" else (5, -12) if name == "128_overlap_32" else (5, 6)
        ax.annotate(row["method"], (row["vectors"], row["ndcg10"]),
                    xytext=offset, textcoords="offset points", fontsize=8,
                    ha="right" if name == "64_overlap_16" else "left")
    ax.set(xlabel="Indexed vectors", ylabel="Mean nDCG@10",
           title="Original SciFact pilot: accuracy versus vector count")
    ax.grid(alpha=.25)
    fig.savefig(root / "results/pilot_tradeoff.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
