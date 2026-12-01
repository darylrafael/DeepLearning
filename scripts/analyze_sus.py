import os
import sys
import numpy as np
import pandas as pd
from scipy import stats


def compute_sus_score(row: pd.Series) -> float:
    """Compute Brooke (1996) 0-100 SUS score for one respondent."""
    odd_items = [row[f"q{i}"] for i in (1, 3, 5, 7, 9)]
    even_items = [row[f"q{i}"] for i in (2, 4, 6, 8, 10)]
    odd_contrib = sum(float(v) - 1.0 for v in odd_items)
    even_contrib = sum(5.0 - float(v) for v in even_items)
    return 2.5 * (odd_contrib + even_contrib)


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join("user_testing", "sus_results.csv")
    if not os.path.exists(csv_path):
        print(f"File '{csv_path}' belum ditemukan.")
        print("Salin 'user_testing/sus_results_template.csv' menjadi 'user_testing/sus_results.csv', isi skor partisipan, lalu jalankan ulang script ini.")
        sys.exit(0)

    df = pd.read_csv(csv_path)
    required_cols = ["participant_id", "task1_pass", "task2_pass", "task3_pass"] + [f"q{i}" for i in range(1, 11)]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {missing}")

    df = df.dropna(subset=[f"q{i}" for i in range(1, 11)]).copy()
    if len(df) < 2:
        raise ValueError(f"Need at least 2 completed respondents to compute 95% CI, found {len(df)}")

    df["sus_score"] = df.apply(compute_sus_score, axis=1)
    df["all_tasks_pass"] = (df[["task1_pass", "task2_pass", "task3_pass"]].astype(int).sum(axis=1) == 3).astype(int)

    n = len(df)
    scores = df["sus_score"].values.astype(np.float64)
    mean_sus = float(np.mean(scores))
    sd_sus = float(np.std(scores, ddof=1))
    se_sus = sd_sus / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_low = mean_sus - t_crit * se_sus
    ci_high = mean_sus + t_crit * se_sus

    total_tasks = n * 3
    passed_tasks = int(df[["task1_pass", "task2_pass", "task3_pass"]].astype(int).values.sum())
    participants_perfect = int(df["all_tasks_pass"].sum())

    print("=== SUS & TASK COMPLETION SUMMARY ===")
    print(f"Respondents (N)              : {n}")
    print(f"Mean SUS Score               : {mean_sus:.2f} +- {sd_sus:.2f}")
    print(f"95% CI (t-dist, df={n-1})      : [{ci_low:.2f}, {ci_high:.2f}] (Target >= 75)")
    print(f"Participant Full Completion  : {participants_perfect}/{n} ({100.0 * participants_perfect / n:.1f}%)")
    print(f"Task-Level Completion Rate   : {passed_tasks}/{total_tasks} ({100.0 * passed_tasks / total_tasks:.1f}%)")
    print("\nPer-Participant Breakdown:")
    print(df[["participant_id", "role", "task1_pass", "task2_pass", "task3_pass", "sus_score"]].to_string(index=False))

    out_summary = os.path.join("reports", "results", "sus_summary.csv")
    df.to_csv(out_summary, index=False)
    print(f"\nSaved detailed SUS scores to {out_summary}")


if __name__ == "__main__":
    main()
