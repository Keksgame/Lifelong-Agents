"""Среда: текстовый бандит с двумя подсказками на карточке.

На каждом шаге sample() выдаёт английское описание. Агент жмёт одну из трёх
кнопок. reward() ставит 1, если кнопка совпала со скрытым правилом z.

α переключает правило, не меняя вид карточек:
  α=0 → z = домен (банкинг / игра / LMS), похожий текст ⇒ то же действие;
  α=1 → z = суффикс A/B/C, похожий текст может требовать разных действий.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# Три кнопки. Номер действия = индекс в этом кортеже.
ACTIONS = ("run_tests", "skip_tests", "ask_review")
N_ACTIONS = len(ACTIONS)

# Сильная подсказка в тексте: тема (домен). Слова style бросаются в глаза MiniLM.
DOMAINS = (
    {
        "name": "banking",
        "style": "fintech banking app",
        "projects": ("PayFlow", "WalletX", "ClearSettle"),
        "features": ("QR payments", "KYC upload", "card limits"),
    },
    {
        "name": "game",
        "style": "multiplayer game client",
        "projects": ("ArenaOS", "RaidForge", "SkyLane"),
        "features": ("matchmaking", "inventory sync", "replay upload"),
    },
    {
        "name": "lms",
        "style": "university testing LMS",
        "projects": ("ExamGate", "MoodleKit", "SkillProbe"),
        "features": ("adaptive quiz", "item bank", "proctoring"),
    },
)

# Одни и те же шаблоны для всех доменов — тексты банковских карточек похожи друг на друга.
TEMPLATES = (
    "In the {project} {style}, a developer finished {feature}. Ready to merge.",
    "Release candidate for {project} ({style}): {feature} is implemented.",
    "{project} team reports {feature} done in this {style}. Choose the next step.",
    "Code review ping: {feature} landed on {project}, a {style}. What now?",
    "CI is green for {feature} on {project} ({style}). Pick an action.",
)

N_DOMAINS = len(DOMAINS)
N_SUFFIXES = N_DOMAINS  # буквы A/B/C, столько же, сколько тем
N_RULES = N_DOMAINS


@dataclass(frozen=True)
class Step:
    """Одна карточка. Агент видит только text и query; z ему не показывают."""

    text: str
    query: str
    domain_id: int  # 0 банкинг, 1 игра, 2 LMS
    suffix_id: int  # 0=A, 1=B, 2=C
    z: int  # скрытое правило = правильная кнопка
    optimal_action: int  # то же, что z; заведено отдельно для читаемости метрик


class TextDecoupledBandit:
    """Генератор карточек. Decoupled = похожесть текста и польза прошлого разведены α."""

    def __init__(self, alpha: float, seed: int = 0):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha = float(alpha)
        self.rng = np.random.default_rng(seed)

    def sample(self) -> Step:
        """Собрать случайную карточку: тема + буква + шаблон, затем выбрать z."""
        domain_id = int(self.rng.integers(0, N_DOMAINS))
        suffix_id = int(self.rng.integers(0, N_SUFFIXES))
        domain = DOMAINS[domain_id]
        # Имя вроде PayFlow-A: база из домена, буква — слабая подсказка.
        project = f"{self.rng.choice(domain['projects'])}-{chr(ord('A') + suffix_id)}"
        feature = str(self.rng.choice(domain["features"]))
        template = str(self.rng.choice(TEMPLATES))
        text = template.format(project=project, style=domain["style"], feature=feature)
        # С вероятностью α правило берётся по букве, иначе по теме.
        use_suffix = self.rng.random() < self.alpha
        z = suffix_id if use_suffix else domain_id
        query = "Choose one action: run_tests, skip_tests, or ask_review."
        return Step(
            text=text,
            query=query,
            domain_id=domain_id,
            suffix_id=suffix_id,
            z=z,
            optimal_action=z,
        )

    def reward(self, step: Step, action: int) -> float:
        """1.0 если агент нажал правильную кнопку, иначе 0.0."""
        return 1.0 if int(action) == step.optimal_action else 0.0


def all_template_texts() -> list[str]:
    """Все возможные тексты карточек — чтобы заранее посчитать эмбеддинги в сетке."""
    texts: list[str] = []
    for domain in DOMAINS:
        for project_base in domain["projects"]:
            for suffix in range(N_SUFFIXES):
                project = f"{project_base}-{chr(ord('A') + suffix)}"
                for feature in domain["features"]:
                    for template in TEMPLATES:
                        texts.append(
                            template.format(
                                project=project,
                                style=domain["style"],
                                feature=feature,
                            )
                        )
    return texts


def preview(alpha: float, n: int = 8, seed: int = 0) -> Sequence[Step]:
    """Несколько карточек для проверки среды: python -m src.env"""
    env = TextDecoupledBandit(alpha=alpha, seed=seed)
    return [env.sample() for _ in range(n)]


if __name__ == "__main__":
    for alpha in (0.0, 1.0):
        print(f"\n=== alpha={alpha} ===")
        for step in preview(alpha):
            print(
                f"z={step.z} domain={step.domain_id} suffix={step.suffix_id} "
                f"opt={ACTIONS[step.optimal_action]}"
            )
            print(f"  {step.text}")
