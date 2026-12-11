"""Configuration models for reproducible simulation runs."""

from dataclasses import dataclass
from sys import float_info


# Dataclass automatycznie tworzy konstruktor i inne metody. frozen=True blokuje zmianę pól po utworzeniu konfiguracji.
@dataclass(frozen=True)
class ExperimentConfig:
    """Parameters shared by simulation experiments."""

    # Wartości bazowe eksperymentu; można je nadpisać podczas tworzenia konfiguracji.
    dimension: int = 512
    # Promień obszaru akceptacji w jednostkach odległości L2.
    threshold: float = 0.5
    # Odchylenie standardowe szumu decyzyjnego; zero wyłącza losowość decyzji.
    noise_sigma: float = 0.0
    # Ziarno do generatora losowego.
    random_seed: int = 42
    # Parametr przewidziany dla kolejnego etapu; wyrocznia sama go nie używa.
    bisection_steps: int = 20

    # Ta metoda jest wywoływana automatycznie po konstruktorze dataklasy.
    def __post_init__(self) -> None:
        # Walidacja
        for name, value, minimum in (
            ("dimension", self.dimension, 2),
            ("random_seed", self.random_seed, 0),
            ("bisection_steps", self.bisection_steps, 1),
        ):
            # Wartości muszą być liczbami całkowitymi i większe lub równe minimalnej wartości.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")

        # Próg i odchylenie mogą być liczbami całkowitymi lub zmiennoprzecinkowymi.
        for name, value in (
            ("threshold", self.threshold),
            ("noise_sigma", self.noise_sigma),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)): 
                raise TypeError(f"{name} must be an int or float")

        # Ograniczenia wykluczają NaN, nieskończoności i wartości poza zakresem float.
        if not 0 < self.threshold <= float_info.max:
            raise ValueError("threshold must be positive and finite")
        # Odchylenie standardowe może być równe zero, w przeciwieństwie do progu.
        if not 0 <= self.noise_sigma <= float_info.max:
            raise ValueError("noise_sigma must be nonnegative and finite")
