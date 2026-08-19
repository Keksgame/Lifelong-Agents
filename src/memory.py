"""Память: K страниц (слотов). Методы отличаются только route (открыть) и update (записать)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import N_ACTIONS


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Похожесть двух уже нормированных векторов: 1 = одинаковые, 0 = ортогональные."""
    return float(np.dot(a, b))


@dataclass(eq=False)
class Slot:
    """Одна страница блокнота: средний вектор текстов и статистика по трём кнопкам."""

    centroid: np.ndarray  # средний эмбеддинг карточек на этой странице
    n: int = 0
    action_reward_sum: np.ndarray = field(
        default_factory=lambda: np.zeros(N_ACTIONS, dtype=np.float64)
    )
    action_count: np.ndarray = field(
        default_factory=lambda: np.zeros(N_ACTIONS, dtype=np.float64)
    )
    good_actions: set[int] = field(default_factory=set)  # кнопки, которые хотя бы раз дали 1
    last_text: str = ""
    split_rules: list = field(default_factory=list)  # оси разреза: (вектор, порог, дочерний слот)
    member_embs: list = field(default_factory=list)  # последние векторы — для обучения роутера
    _MEMBER_CAP = 24

    def mean_rewards(self) -> np.ndarray:
        """Средняя награда каждой кнопки на этой странице."""
        return self.action_reward_sum / np.clip(self.action_count, 1.0, None)

    def best_action(self) -> int:
        """Кнопка с лучшей средней наградой среди тех, что уже пробовали."""
        if self.n == 0:
            return 0
        means = self.mean_rewards()
        seen = self.action_count > 0
        if not np.any(seen):
            return 0
        masked = np.where(seen, means, -np.inf)
        return int(np.argmax(masked))

    def summary(self) -> str:
        if self.n == 0:
            return "Empty memory slot."
        action_names = ("run_tests", "skip_tests", "ask_review")
        best = action_names[self.best_action()]
        return (
            f"Compressed memory slot with {self.n} past outcomes. "
            f"Preferred action: {best}. Last situation: {self.last_text}"
        )

    def policy_text(self) -> str:
        """Короткая фраза для MiniLM: голова читает только это, не всю историю."""
        if self.n == 0:
            return "Empty memory slot. No preferred action yet."
        action_names = ("run_tests", "skip_tests", "ask_review")
        best = action_names[self.best_action()]
        return f"Memory slot preferred action is {best}."

    def add(self, emb: np.ndarray, action: int, reward: float, text: str) -> None:
        """Дописать исход: обновить средний вектор, счётчики и список успешных кнопок."""
        if self.n == 0:
            self.centroid = emb.astype(np.float32).copy()
        else:
            self.centroid = (self.centroid * self.n + emb) / (self.n + 1)
            norm = np.linalg.norm(self.centroid)
            if norm > 0:
                self.centroid = self.centroid / norm
        self.n += 1
        self.action_reward_sum[action] += reward
        self.action_count[action] += 1
        if reward >= 1.0:
            self.good_actions.add(int(action))
        self.last_text = text
        self.member_embs.append(emb.astype(np.float32).copy())
        if len(self.member_embs) > self._MEMBER_CAP:
            self.member_embs = self.member_embs[-self._MEMBER_CAP :]

    def absorb(self, other: "Slot") -> None:
        """Склеить другую страницу в эту (когда K полон, а нужен новый сплит)."""
        if other.n == 0:
            return
        if self.n == 0:
            self.centroid = other.centroid.copy()
        else:
            total = self.n + other.n
            self.centroid = (self.centroid * self.n + other.centroid * other.n) / total
            norm = np.linalg.norm(self.centroid)
            if norm > 0:
                self.centroid = self.centroid / norm
        self.n += other.n
        self.action_reward_sum += other.action_reward_sum
        self.action_count += other.action_count
        self.good_actions |= other.good_actions
        if other.last_text:
            self.last_text = other.last_text
        self.member_embs.extend(other.member_embs)
        if len(self.member_embs) > self._MEMBER_CAP:
            self.member_embs = self.member_embs[-self._MEMBER_CAP :]

    def has_conflict(self) -> bool:
        """Страница противоречит себе: на ней уже два разных успешных действия."""
        return len(self.good_actions) > 1


class BaseMemory:
    """Общий интерфейс: route открывает страницу, update записывает исход."""
    name = "base"

    def __init__(self, k: int, n_actions: int = N_ACTIONS):
        self.k = int(k)
        self.n_actions = n_actions
        self.slots: list[Slot] = []

    def route(self, emb: np.ndarray, text: str, z: int | None = None) -> int:
        raise NotImplementedError

    def selected_slot(self, slot_id: int) -> Slot:
        return self.slots[slot_id]

    def update(
        self,
        slot_id: int,
        emb: np.ndarray,
        action: int,
        reward: float,
        text: str,
    ) -> int:
        raise NotImplementedError

    def _nearest(self, emb: np.ndarray) -> int:
        """Номер страницы с самым похожим центроидом."""
        sims = [_cosine(emb, s.centroid) for s in self.slots]
        return int(np.argmax(sims))

    def _new_slot(self, emb: np.ndarray) -> int:
        """Добавить пустую страницу и вернуть её индекс."""
        self.slots.append(Slot(centroid=emb.astype(np.float32).copy()))
        return len(self.slots) - 1


class SlotRouter:
    """Линейный классификатор «вектор карточки → номер страницы». Только у decision."""

    def __init__(self, dim: int, k: int, lr: float = 5e-2):
        self.k = k
        self.net = nn.Linear(dim, k)
        self.opt = torch.optim.SGD(self.net.parameters(), lr=lr)
        self.ready = False

    def fit(self, embs: list[np.ndarray], labels: list[int], steps: int = 40) -> None:
        """Доучить после сплита: члены старой страницы → старый id, конфликтный пример → новый."""
        if len(embs) < 2 or len(set(labels)) < 2:
            return
        x = torch.tensor(np.stack(embs), dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.long)
        self.net.train()
        for _ in range(steps):
            loss = F.cross_entropy(self.net(x), y)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        self.ready = True

    def predict(self, emb: np.ndarray, n_slots: int) -> int:
        """Какую страницу открыть. Лишние выходы головы обрезаем, если слотов меньше K."""
        with torch.no_grad():
            logits = self.net(torch.tensor(emb, dtype=torch.float32))
            logits = logits[:n_slots]
        return int(torch.argmax(logits).item())


class RecencyMemory(BaseMemory):
    """Помнить только последнее: route всегда возвращает страницу последней записи."""

    name = "recency"

    def __init__(self, k: int, n_actions: int = N_ACTIONS):
        super().__init__(k, n_actions)
        self.slots = [Slot(centroid=np.zeros(1, dtype=np.float32)) for _ in range(self.k)]
        self._write = 0
        self._last = 0
        self._filled = 0

    def route(self, emb: np.ndarray, text: str, z: int | None = None) -> int:
        if self._filled == 0:
            return 0
        return self._last

    def update(self, slot_id: int, emb: np.ndarray, action: int, reward: float, text: str) -> int:
        # Кольцевой буфер: перезаписываем слот _write % K, как в очереди фиксированной длины.
        idx = self._write % self.k
        self.slots[idx] = Slot(centroid=emb.astype(np.float32).copy())
        self.slots[idx].add(emb, action, reward, text)
        self._last = idx
        self._write += 1
        self._filled = min(self.k, self._filled + 1)
        return idx


class SemanticMemory(BaseMemory):
    """Кластеры по похожести текста. Конфликт действий страницу не режет."""

    name = "semantic"
    new_cluster_threshold = 0.55

    def route(self, emb: np.ndarray, text: str, z: int | None = None) -> int:
        if not self.slots:
            return self._new_slot(emb)
        nearest = self._nearest(emb)
        sim = _cosine(emb, self.slots[nearest].centroid)
        if len(self.slots) < self.k and sim < self.new_cluster_threshold:
            # Мало похоже на все страницы и ещё есть свободный K — заводим новую.
            return self._new_slot(emb)
        return nearest

    def update(self, slot_id: int, emb: np.ndarray, action: int, reward: float, text: str) -> int:
        self.slots[slot_id].add(emb, action, reward, text)
        return slot_id


class DecisionMemory(BaseMemory):
    """Ядро DeMem: режем страницу только если на ней два разных успешных действия."""

    name = "decision"
    aggressive = False
    use_router = True

    def __init__(self, k: int, n_actions: int = N_ACTIONS):
        super().__init__(k, n_actions)
        self.router: SlotRouter | None = None

    def _ensure_router(self, dim: int) -> None:
        if self.router is None:
            self.router = SlotRouter(dim, self.k)

    def route(self, emb: np.ndarray, text: str, z: int | None = None) -> int:
        if not self.slots:
            return self._new_slot(emb)
        if self.use_router and self.router is not None and self.router.ready and len(self.slots) > 1:
            pred = self.router.predict(emb, len(self.slots))
            if 0 <= pred < len(self.slots):
                return pred
        # Роутер ещё не готов: ближайший центроид, затем прыжки по осям прошлых сплитов.
        current = self.slots[self._nearest(emb)]
        for _ in range(8):
            moved = False
            for axis, thresh, child in current.split_rules:
                if child not in self.slots:
                    continue
                if float(np.dot(emb, axis)) > thresh:
                    current = child
                    moved = True
                    break
            if not moved:
                break
        return next(i for i, slot in enumerate(self.slots) if slot is current)

    def update(self, slot_id: int, emb: np.ndarray, action: int, reward: float, text: str) -> int:
        self._ensure_router(int(emb.shape[0]))
        slot = self.slots[slot_id]
        slot.add(emb, action, reward, text)
        conflict = self.aggressive or slot.has_conflict()
        if not conflict:
            return slot_id
        if len(self.slots) >= self.k:
            # Нет свободной страницы: сначала пытаемся склеить две совместимые.
            if not self._merge_compatible(exclude=slot):
                idx = next(i for i, s in enumerate(self.slots) if s is slot)
                self._fit_router()
                return idx
        slot_id = next(i for i, s in enumerate(self.slots) if s is slot)
        new_id = self._split_last(slot_id, emb, action, reward, text)
        self._fit_router()
        return new_id

    def _fit_router(self) -> None:
        if not self.use_router or self.router is None:
            return
        embs: list[np.ndarray] = []
        labels: list[int] = []
        for i, slot in enumerate(self.slots):
            for member in slot.member_embs:
                embs.append(member)
                labels.append(i)
        self.router.fit(embs, labels)

    def _split_last(
        self,
        slot_id: int,
        emb: np.ndarray,
        action: int,
        reward: float,
        text: str,
    ) -> int:
        parent = self.slots[slot_id]
        parent_centroid = parent.centroid.copy()
        # Последний исход уезжает на новую страницу — вычитаем его из родителя.
        if reward >= 1.0:
            parent.good_actions.discard(int(action))
        parent.n = max(0, parent.n - 1)
        parent.action_reward_sum[action] -= reward
        parent.action_count[action] = max(0.0, parent.action_count[action] - 1.0)
        if parent.member_embs:
            parent.member_embs.pop()
        new_id = self._new_slot(emb)
        child = self.slots[new_id]
        child.add(emb, action, reward, text)
        axis = emb - parent_centroid
        norm = float(np.linalg.norm(axis))
        if norm > 1e-6:
            # Ось разреза: «в сторону нового примера» vs «в сторону старого центра».
            axis = axis / norm
            thresh = 0.5 * float(np.dot(emb + parent_centroid, axis))
            parent.split_rules.append((axis.astype(np.float32), thresh, child))
        return new_id

    def _merge_compatible(self, exclude: Slot) -> bool:
        for i, left in enumerate(self.slots):
            if left is exclude or left.n == 0:
                continue
            for j in range(i + 1, len(self.slots)):
                right = self.slots[j]
                if right is exclude or right.n == 0:
                    continue
                if not self._can_share(left, right):
                    continue
                left.absorb(right)
                del self.slots[j]
                return True
        return False

    @staticmethod
    def _can_share(a: Slot, b: Slot) -> bool:
        if a.good_actions and b.good_actions:
            return bool(a.good_actions & b.good_actions)
        if a.n == 0 or b.n == 0:
            return True
        return a.best_action() == b.best_action()


class AggressiveDecisionMemory(DecisionMemory):
    """Контроль: резать почти всегда, линейный роутер не включать."""
    name = "aggressive"
    aggressive = True
    use_router = False


class RandomMemory(BaseMemory):
    """Контроль: открывать случайную страницу."""
    name = "random"

    def __init__(self, k: int, n_actions: int = N_ACTIONS, seed: int = 0):
        super().__init__(k, n_actions)
        self.rng = np.random.default_rng(seed)

    def route(self, emb: np.ndarray, text: str, z: int | None = None) -> int:
        if len(self.slots) < self.k:
            return self._new_slot(emb)
        return int(self.rng.integers(0, len(self.slots)))

    def update(self, slot_id: int, emb: np.ndarray, action: int, reward: float, text: str) -> int:
        self.slots[slot_id].add(emb, action, reward, text)
        return slot_id


class OracleMemory(BaseMemory):
    """Линейка, не ученик: страница = скрытое правило z. Остальным z не дают."""

    name = "oracle"

    def __init__(self, k: int = 8, n_actions: int = N_ACTIONS, n_rules: int = 3):
        super().__init__(max(k, n_rules), n_actions)
        self.n_rules = n_rules
        dim_placeholder = 1
        self.slots = [
            Slot(centroid=np.zeros(dim_placeholder, dtype=np.float32))
            for _ in range(n_rules)
        ]

    def route(self, emb: np.ndarray, text: str, z: int | None = None) -> int:
        if z is None:
            raise ValueError("OracleMemory requires z")
        return int(z)

    def update(self, slot_id: int, emb: np.ndarray, action: int, reward: float, text: str) -> int:
        self.slots[slot_id].add(emb, action, reward, text)
        return slot_id


def make_memory(name: str, k: int, seed: int = 0) -> BaseMemory:
    """Фабрика для сетки: строка из run_grid.py → нужный класс памяти."""
    name = name.lower()
    if name == "recency":
        return RecencyMemory(k)
    if name == "semantic":
        return SemanticMemory(k)
    if name == "decision":
        return DecisionMemory(k)
    if name == "aggressive":
        return AggressiveDecisionMemory(k)
    if name == "random":
        return RandomMemory(k, seed=seed)
    if name == "oracle":
        return OracleMemory(k)
    raise ValueError(f"unknown memory: {name}")
