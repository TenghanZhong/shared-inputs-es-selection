import csv
import json
from pathlib import Path

import numpy as np

from selection import summarize_choices


def main():
    root = Path(__file__).resolve().parent
    config = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    results = root / "results"
    archive = np.load(results / "main_choices.npz", allow_pickle=False)
    with (results / "budget_results.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["group"] == "main"]
    _, bootstrap_seed = np.random.SeedSequence([config["seed"], 0]).spawn(2)
    random = np.random.default_rng(bootstrap_seed)
    np.testing.assert_array_equal(archive["n"], config["budgets_per_rule"])
    np.testing.assert_array_equal(archive["multipliers"], config["multipliers"])
    assert archive["choices"].shape == (4, config["main_replicates"], 2)
    for index, row in enumerate(rows):
        stats = summarize_choices(archive["choices"][index], archive["risks"], config["bootstrap_replicates"], random)
        for field, value in stats.items():
            np.testing.assert_allclose(value, float(row[field]), rtol=0, atol=1e-10)
        assert int(row["total_budget"]) == 5 * config["budgets_per_rule"][index]
    print("Verified four primary budgets, 40,000 paired choices, and their bootstrap intervals.")


if __name__ == "__main__":
    main()
