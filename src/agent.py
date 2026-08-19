"""Агент: память выбирает страницу, линейная голова нажимает кнопку."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import MiniLMEncoder
from .env import N_ACTIONS
from .memory import BaseMemory, Slot


class LinearSlotPolicy(nn.Module):
    """Три числа (логиты кнопок) из вектора страницы.

    query_emb принимается, но в голове не используется: запрос нужен памяти
    для route, а кнопку выбираем по содержимому уже открытой страницы.
    """

    def __init__(self, dim: int, n_actions: int = N_ACTIONS):
        super().__init__()
        self.head = nn.Linear(dim, n_actions)

    def forward(self, query_emb: torch.Tensor, slot_emb: torch.Tensor) -> torch.Tensor:
        return self.head(slot_emb)


class SlotAgent:
    """Один проход: закодировать карточку → route → закодировать страницу → кнопка."""

    def __init__(
        self,
        encoder: MiniLMEncoder,
        memory: BaseMemory,
        epsilon: float = 0.1,
        lr: float = 5e-2,
        seed: int = 0,
    ):
        self.encoder = encoder
        self.memory = memory
        self.epsilon = epsilon  # доля случайных нажатий, чтобы пробовать другие кнопки
        self.rng = np.random.default_rng(seed)
        self.policy = LinearSlotPolicy(encoder.dim, N_ACTIONS)
        self.opt = torch.optim.SGD(self.policy.parameters(), lr=lr)
        # Запоминаем тензоры последнего act(), чтобы learn() знал, что обновлять.
        self._last_query_emb: np.ndarray | None = None
        self._last_slot_emb: np.ndarray | None = None
        self._last_logits: torch.Tensor | None = None
        self._teacher: int | None = None

    def act(self, text: str, query: str, z: int | None = None) -> tuple[int, int, Slot]:
        """Вернуть (кнопка, номер страницы, сама страница). z только для oracle."""
        query_text = f"{text}\n{query}"
        query_emb = self.encoder.encode(query_text)
        slot_id = self.memory.route(query_emb, text, z=z)
        slot = self.memory.selected_slot(slot_id)
        slot_emb = self.encoder.encode(slot.policy_text())
        q = torch.tensor(query_emb, dtype=torch.float32)
        s = torch.tensor(slot_emb, dtype=torch.float32)
        logits = self.policy(q, s)
        # Пустая страница или ε-жадность: жмём случайно, иначе берём argmax головы.
        if slot.n == 0 or self.rng.random() < self.epsilon:
            action = int(self.rng.integers(0, N_ACTIONS))
        else:
            action = int(torch.argmax(logits).item())
        self._last_query_emb = query_emb
        self._last_slot_emb = slot_emb
        self._last_logits = logits
        # Учитель для CE: какая кнопка на странице пока лучше по средним наградам.
        self._teacher = slot.best_action() if slot.n > 0 else None
        return action, slot_id, slot

    def learn(self, action: int, reward: float) -> None:
        """Три шага SGD: усилить выбранную кнопку при награде 1 и копировать teacher."""
        if self._last_logits is None:
            return
        for _ in range(3):
            q = torch.tensor(self._last_slot_emb, dtype=torch.float32)
            logits = self.policy.head(q)
            logp = F.log_softmax(logits, dim=-1)
            # Награда 1 поднимает logp[action], награда 0 слегка опускает.
            loss = -(float(reward) * logp[action] - (1.0 - float(reward)) * logp[action] * 0.25)
            if self._teacher is not None:
                teacher = torch.tensor(self._teacher, dtype=torch.long)
                loss = loss + 1.5 * F.cross_entropy(logits.unsqueeze(0), teacher.unsqueeze(0))
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

    def observe(
        self,
        slot_id: int,
        text: str,
        action: int,
        reward: float,
        z: int | None = None,
    ) -> int:
        """Записать исход в память, затем обновить голову. Может вернуть новый slot_id после сплита."""
        query_emb = self._last_query_emb
        if query_emb is None:
            query_emb = self.encoder.encode(text)
        new_id = self.memory.update(slot_id, query_emb, action, reward, text)
        self.learn(action, reward)
        return new_id
