"""Сетка эксперимента: все памяти × K × α × сиды → JSON, таблица, два графика.

Точка входа: python experiments/run_grid.py
Только картинки из уже посчитанного grid.json: python experiments/run_grid.py --plots-only
"""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.encoder import MiniLMEncoder
from src.env import all_template_texts
from src.run import RunResult, run_episode

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Клетки сетки. Oracle считаем только при K=3: ему хватает трёх страниц (по числу правил).
STRATEGIES = ("recency", "semantic", "decision", "aggressive", "random", "oracle")
KS = (1, 3, 8)
ALPHAS = (0.0, 0.5, 1.0)
SEEDS = (0, 1, 2)
STEPS = 240


def run_grid() -> list[RunResult]:
    """Прогнать все клетки. MiniLM грузится один раз, шаблоны карточек кодируются заранее."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    encoder = MiniLMEncoder()
    encoder.encode_many(all_template_texts())
    encoder.encode_many(
        [
            "Empty memory slot.",
            "Empty memory slot. No preferred action yet.",
            "Memory slot preferred action is run_tests.",
            "Memory slot preferred action is skip_tests.",
            "Memory slot preferred action is ask_review.",
            "Choose one action: run_tests, skip_tests, or ask_review.",
        ]
    )

    results: list[RunResult] = []
    jobs = []
    for strategy in STRATEGIES:
        for k in KS:
            for alpha in ALPHAS:
                if strategy == "oracle" and k != 3:
                    continue
                for seed in SEEDS:
                    jobs.append((strategy, k, alpha, seed))

    for i, (strategy, k, alpha, seed) in enumerate(jobs, start=1):
        print(f"[{i}/{len(jobs)}] {strategy} K={k} alpha={alpha} seed={seed}", flush=True)
        result = run_episode(
            encoder,
            strategy=strategy,
            k=k,
            alpha=alpha,
            seed=seed,
            steps=STEPS,
        )
        results.append(result)

    payload = [r.__dict__ for r in results]
    (RESULTS_DIR / "grid.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return results


def _agg(results: list[RunResult], key: str) -> dict[tuple, tuple[float, float]]:
    """Среднее и стд. по сидам для каждой клетки (strategy, K, α)."""
    buckets: dict[tuple, list[float]] = defaultdict(list)
    for r in results:
        buckets[(r.strategy, r.k, r.alpha)].append(getattr(r, key))
    out = {}
    for k, vals in buckets.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = (float(arr.mean()), float(arr.std(ddof=0)))
    return out


def write_table(results: list[RunResult]) -> str:
    acc = _agg(results, "late_accuracy")
    dist = _agg(results, "late_distortion")
    lines = [
        "| strategy | K | alpha | late acc | late distortion |",
        "|---|---:|---:|---:|---:|",
    ]
    for strategy in STRATEGIES:
        for k in KS:
            for alpha in ALPHAS:
                key = (strategy, k, alpha)
                if key not in acc:
                    continue
                a_m, a_s = acc[key]
                d_m, d_s = dist[key]
                lines.append(
                    f"| {strategy} | {k} | {alpha:g} | "
                    f"{a_m:.3f} ± {a_s:.3f} | {d_m:.3f} ± {d_s:.3f} |"
                )
    table = "\n".join(lines) + "\n"
    (RESULTS_DIR / "table.md").write_text(table, encoding="utf-8")
    return table


def plot_results(results: list[RunResult]) -> None:
    """Два графика: точность vs α при K=3 и точность vs K при α=1."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    acc = _agg(results, "late_accuracy")
    plot_strats = ("recency", "semantic", "decision", "random")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    k_fixed = 3
    for strategy in plot_strats:
        xs, ys, es = [], [], []
        for alpha in ALPHAS:
            key = (strategy, k_fixed, alpha)
            if key not in acc:
                continue
            m, s = acc[key]
            xs.append(alpha)
            ys.append(m)
            es.append(s)
        ax.errorbar(xs, ys, yerr=es, marker="o", label=strategy)
    ax.set_xlabel("расхождение α")
    ax.set_ylabel("поздняя точность")
    ax.set_title("K=3")
    ax.set_ylim(0.2, 1.0)
    ax.legend(title="память")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "vs_alpha.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    alpha_fixed = 1.0
    for strategy in plot_strats:
        xs, ys, es = [], [], []
        for k in KS:
            key = (strategy, k, alpha_fixed)
            if key not in acc:
                continue
            m, s = acc[key]
            xs.append(k)
            ys.append(m)
            es.append(s)
        ax.errorbar(xs, ys, yerr=es, marker="o", label=strategy)
    ax.set_xlabel("бюджет памяти K")
    ax.set_ylabel("поздняя точность")
    ax.set_title("α=1")
    ax.set_ylim(0.2, 1.0)
    ax.legend(title="память")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "vs_k.png", dpi=140)
    plt.close(fig)


def load_results() -> list[RunResult]:
    """Прочитать уже посчитанный grid.json, чтобы перерисовать графики без нового прогона."""
    payload = json.loads((RESULTS_DIR / "grid.json").read_text(encoding="utf-8"))
    return [RunResult(**row) for row in payload]


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--plots-only":
        results = load_results()
    else:
        results = run_grid()
        write_table(results)
    plot_results(results)
    print(f"Wrote {RESULTS_DIR / 'vs_alpha.png'}")
    print(f"Wrote {RESULTS_DIR / 'vs_k.png'}")


if __name__ == "__main__":
    main()
