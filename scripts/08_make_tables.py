"""Writes the tables of the paper as LaTeX to results/tables, from the CSV files in results/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scores import SIGN  # noqa: E402
from src.statistics import bootstrap_mean, grid  # noqa: E402
from src.study import CLUSTERS, CONFIRMATION_MONTHS, NO_TOP_USER, RESULTS, read_csv  # noqa: E402

OUT = RESULTS / "tables"
NAME = {"MAE": "MAE", "RMSE": "RMSE", "logMAE": "Log-MAE", "MAPE": "MAPE", "Pearson": "Pearson", "Spearman": "Spearman",
        "Kendall": "Kendall", "SPT": "SPT score", "GPU-weighted": "GPU-weighted score"}
MONTH = {"05": "May", "06": "June", "07": "July", "08": "August"}
BOTH = (("alignment", 2, max, "Alignment"), ("selection_loss", 1, min, "Selection loss (percentage points)"))


def number(x, digits):
    s = f"{x:.{digits}f}"
    return (s.lstrip("-") if float(s) == 0 else s).replace("-", "$-$")


def interval(values, digits):
    m, lo, hi = bootstrap_mean(values)
    return f"{number(m, digits)} [{number(lo, digits)}, {number(hi, digits)}]"


def bold_best(values, digits, best):
    rounded = [round(v, digits) for v in values]
    return [r"\textbf{" + number(v, digits) + "}" if r == best(rounded) else number(v, digits) for v, r in zip(values, rounded)]


def section(title, columns, first):
    return ("" if first else "\\midrule ") + f"\\multicolumn{{{columns}}}{{l}}{{\\emph{{{title}}}}} \\\\"


def write(name, caption, label, columns, head, rows, wide=True, size="\\footnotesize"):
    env = "table*" if wide else "table"
    (OUT / f"{name}.tex").write_text(
        f"\\begin{{{env}}}[!tbp]\n\\centering{size}\n\\caption{{{caption}}}\n\\label{{tab:{label}}}\n"
        f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n{head} \\\\\n\\midrule\n" + "\n".join(rows) +
        f"\n\\bottomrule\n\\end{{tabular}}\n\\end{{{env}}}\n")


# ---- workloads ----
rows = []
for r in read_csv("workloads.csv").itertuples():
    cluster, _, month = r.workload.partition("-")
    if r.workload in ("Venus-06", "Venus-05"):
        rows.append(section("Helios, " + ("exploration month" if month == "06" else "confirmation months"), 10, False))
    name = f"{cluster}, {MONTH[month]}" if month else "Alibaba PAI"
    rows.append(f"{name} & {r.jobs:,} & {r.span_h:.0f} & {r.median_runtime_s:,.0f} & {r.p99_runtime_s:,.0f} & {r.runtime_in_top_1pct:.0f}"
                f" & {r.jobs_of_top_user:.0f} & {r.jobs_above_one_gpu:.0f} & {r.natural_load:.2f} & {r.predictors} \\\\")
write("tab_workloads",
      "The workloads. All figures describe the test jobs. Natural load is the offered GPU load on 256 GPUs before the arrivals are "
      "rescaled. Predictors is the number of learned predictors that are not constant", "workloads", "lrrrrrrrrr",
      " & & Span & Median & 99th pct. & Runtime in & Jobs of & Jobs with & Natural & \\\\\n"
      "Workload & Jobs & (h) & (s) & (s) & top 1\\% (\\%) & top user (\\%) & $>$1 GPU (\\%) & load & Predictors", rows,
      size="\\footnotesize\\setlength{\\tabcolsep}{4.5pt}")

# ---- exploration, moderate load ----
d = read_csv("exploration.csv")
d = d[d.setting == "moderate"]
names = ["Alibaba"] + [f"{c}-06" for c in CLUSTERS] + ["Earth-06" + NO_TOP_USER]
rows = []
for k, digits, best, title in BOTH:
    p = d.pivot(index="metric", columns="workload", values=k).loc[list(SIGN)]
    cells = [bold_best(p[w].tolist(), digits, best) for w in names]
    rows.append(section(title, 7, not rows))
    rows += [f"{NAME[m]} & " + " & ".join(c[i] for c in cells) + r" \\" for i, m in enumerate(SIGN)]
write("tab_explore",
      "Exploration workloads at moderate load. Alignment is the rank correlation between a metric and the JCT reduction across "
      "the learned predictors. Selection loss is the JCT reduction given up by deploying the predictor that the metric ranks "
      "first. The best value in each column is in bold", "explore", "lrrrrrr",
      " & Alibaba & Venus & Uranus & Saturn & Earth & Earth without top user", rows)

# ---- confirmation, mean over the workloads ----
moderate, backlog = read_csv("confirmation_moderate.csv"), read_csv("confirmation_backlog.csv")
rows = [f"{NAME[m]} & " + " & ".join(interval(grid(t, m, k), digits) for t in (moderate, backlog) for k, digits, *_ in BOTH)
        + r" \\" for m in SIGN]
write("tab_confirm",
      "Confirmation workloads, mean over 12 workloads with 95\\% bootstrap intervals. Selection loss is in percentage points of "
      "JCT reduction. Backlog is a load of 8", "confirm", "lrrrr",
      " & \\multicolumn{2}{c}{Moderate load} & \\multicolumn{2}{c}{Backlog} \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
      "Metric & Alignment & Selection loss & Alignment & Selection loss", rows)

# ---- confirmation, every workload ----
for table, name, label, setting in ((moderate, "tab_confirm_all", "confirmall", "at moderate load"),
                                    (backlog, "tab_confirm_all_backlog", "confirmallbacklog", "at a load of 8")):
    rows = []
    for k, digits, best, title in BOTH:
        p = table.pivot(index="workload", columns="metric", values=k)[list(SIGN)]
        rows.append(section(title, 10, not rows))
        rows += [f"{c}, {MONTH[m]} & " + " & ".join(bold_best(p.loc[f"{c}-{m}"].tolist(), digits, best)) + r" \\"
                 for m in CONFIRMATION_MONTHS for c in CLUSTERS]
    write(name, f"Every confirmation workload {setting}. The best value in each row is in bold", label, "l" + "r" * 9,
          "Workload & " + " & ".join(NAME[m].replace(" score", "") for m in SIGN), rows)

# ---- what an operator gets ----
d = read_csv("selection.csv").set_index("workload")
rows = []
for k, name in (("true_runtime", "True runtimes (not available in practice)"), ("best", "Best learned predictor (known afterwards)"),
                ("by_GPU-weighted", "Selected by GPU-weighted score"), ("by_SPT", "Selected by SPT score"),
                ("by_Pearson", "Selected by Pearson's $r$"), ("by_RMSE", "Selected by RMSE"),
                ("fewest_gpus", "Fewest GPUs first, no prediction"), ("user_mean", "User's mean runtime"),
                ("by_Spearman", "Selected by Spearman's $\\rho$"), ("user_last2", "User's last two jobs"),
                ("average", "Average learned predictor"), ("by_MAE", "Selected by MAE")):
    rows.append(f"{name} & {interval(d[k].to_numpy().reshape(len(CLUSTERS), -1), 1)} & {number(d[k].min(), 1)} \\\\")
write("tab_operator",
      "JCT reduction in percent on the 12 confirmation workloads at moderate load. Mean with 95\\% bootstrap interval, and the "
      "lowest value on any workload. The best learned predictor is the one with the highest mean over the three loads, so "
      "differences in this table deviate slightly from the selection loss", "operator",
      "@{}>{\\raggedright\\arraybackslash}p{3.6cm}rr@{}", "Queue order & Mean & Lowest", rows, wide=False)

# ---- robustness, mean over the 16 Helios workloads ----
d = read_csv("robustness.csv")
d = d[~d.workload.str.startswith("Alibaba")]
metrics = ["MAE", "RMSE", "Pearson", "Spearman", "SPT", "GPU-weighted"]
rows = []
for k, digits, best, title in BOTH:
    rows.append(section(title, 7, not rows))
    for v, name in (("main", "Main setting"), ("backfill", "EASY backfilling"), ("64_gpus", "64 GPUs"),
                    ("shuffled_ties", "Shuffled simultaneous arrivals"), ("gpu_time", "Queue ordered by GPU time")):
        mean = d[d.variant == v].groupby("metric")[k].mean()[metrics]
        rows.append(f"{name} & " + " & ".join(bold_best(mean.tolist(), digits, best)) + r" \\")
write("tab_robust",
      "Robustness. Mean over the 16 Helios workloads at moderate load. Each row changes one thing in the main setting. The best "
      "value in each row is in bold", "robust", "lrrrrrr", "Setting & " + " & ".join(NAME[m] for m in metrics), rows)
