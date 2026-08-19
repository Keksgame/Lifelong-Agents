"""Один эпизод: 240 раз карточка → кнопка → награда → запись в память."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .agent import SlotAgent
from .encoder import MiniLMEncoder
from .env import TextDecoupledBandit
from .memory import make_memory


@dataclass
class RunResult:
    """Итог одного запуска. late_* считаются только на второй половине шагов."""

    strategy: str
    k: int
    alpha: float
    seed: int
    steps: int
    accuracy: float
    late_accuracy: float
    regret: float
    distortion: float  # доля шагов, где лучшая кнопка страницы ≠ правильной
    late_distortion: float
    n_slots_final: int
    n_splits: int


def run_episode(
    encoder: MiniLMEncoder,
    strategy: str,
    k: int,
    alpha: float,
    seed: int,
    steps: int = 240,
    epsilon: float = 0.12,
    lr: float = 5e-2,
) -> RunResult:
    """Собрать среду, память и агента и прогнать steps шагов с одним сидом."""
    env = TextDecoupledBandit(alpha=alpha, seed=seed)
    memory = make_memory(strategy, k=k, seed=seed)
    # Сид агента сдвинут, чтобы случайность ε не совпадала с генератором карточек.
    agent = SlotAgent(encoder, memory, epsilon=epsilon, lr=lr, seed=seed + 17)

    hits = 0
    late_hits = 0
    distortion_hits = 0
    late_distortion = 0
    regret = 0.0
    n_splits = 0
    half = steps // 2
    late_n = 0

    for t in range(steps):
        step = env.sample()
        # Скрытое правило отдаём только жулику-oracle.
        z = step.z if strategy == "oracle" else None
        action, slot_id, slot = agent.act(step.text, step.query, z=z)
        reward = env.reward(step, action)
        hits += int(reward)
        regret += 1.0 - reward
        slot_action = slot.best_action() if slot.n > 0 else -1
        distorted = int(slot_action != step.optimal_action)
        distortion_hits += distorted
        if t >= half:
            late_hits += int(reward)
            late_distortion += distorted
            late_n += 1
        slots_before = len(memory.slots)
        agent.observe(slot_id, step.text, action, reward, z=z)
        if len(memory.slots) > slots_before:
            n_splits += 1

    late_n = max(late_n, 1)
    return RunResult(
        strategy=strategy,
        k=k,
        alpha=alpha,
        seed=seed,
        steps=steps,
        accuracy=hits / steps,
        late_accuracy=late_hits / late_n,
        regret=regret,
        distortion=distortion_hits / steps,
        late_distortion=late_distortion / late_n,
        n_slots_final=len(memory.slots),
        n_splits=n_splits,
    )


def result_dict(result: RunResult) -> dict:
    return asdict(result)


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))
