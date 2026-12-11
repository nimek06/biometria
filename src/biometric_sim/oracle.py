"""Local threshold verification for synthetic vectors."""

from math import dist

import numpy as np

from biometric_sim.config import ExperimentConfig


# Wspólny walidator szablonu i zapytań; name identyfikuje argument w komunikacie błędu.
def _validate_vector(vector: np.ndarray, dimension: int, name: str) -> np.ndarray:
    # Kontrakt wymaga tablicy NumPy z typem float64, bez automatycznej konwersji list.
    if not isinstance(vector, np.ndarray) or vector.dtype != np.float64:
        raise TypeError(f"{name} must be a numpy.ndarray with dtype float64")
    # Oczekujemy jednego wektora o d współrzędnych, a nie macierzy (1, d).
    if vector.shape != (dimension,):
        raise ValueError(f"{name} must have shape ({dimension},)")
    # Uzyskujemy zwykłą tablicę NumPy bez zmiany jej współrzędnych.
    array = np.asarray(vector)
    # Każda współrzędna musi być skończona: bez NaN oraz dodatniej i ujemnej nieskończoności.
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite coordinates")
    return array


class BiometricOracle:
    """Verify synthetic vectors against a private reference template."""

    def __init__(
        self,
        template: np.ndarray,
        config: ExperimentConfig,
        *,
        rng: np.random.Generator,
    ) -> None:
        # Sprawdzamy typ konfiguracji i generatora przekazanych do konstruktora.
        if not isinstance(config, ExperimentConfig):
            raise TypeError("config must be an ExperimentConfig")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")

        # Kopiujemy szablon, aby zmiana oryginalnej tablicy nie zmieniła stanu wyroczni.
        self._template = _validate_vector(template, config.dimension, "template").copy()
        self._config = config
        # Korzystamy z przekazanego generatora, a nie z globalnego stanu NumPy.
        self._rng = rng
        # Nowa instancja zaczyna bez wykonanych zapytań.
        self._query_count = 0

    # Właściwość tylko do odczytu: publiczny interfejs nie udostępnia settera licznika.
    @property
    def query_count(self) -> int:
        """Return the number of valid verification queries."""
        return self._query_count

    def verify(self, q: np.ndarray) -> bool:
        """Check whether q satisfies the L2 threshold for this query."""
        # Walidacja przed zmianą stanu: błędne zapytanie nie zużywa losowania ani licznika.
        query = _validate_vector(q, self._config.dimension, "q")
        # Liczymy każde poprawne zapytanie, niezależnie od wyniku decyzji.
        self._query_count += 1

        # Próg bazowy pozostaje niezmienny; efektywny próg dotyczy tylko tej decyzji.
        effective_threshold = float(self._config.threshold)
        sigma = self._config.noise_sigma
        # Losujemy szum tylko przy dodatnim odchyleniu; sigma=0 nie zmienia stanu RNG.
        if sigma > 0:
            # normal przyjmuje średnią i odchylenie standardowe, nie wariancję.
            effective_threshold += self._rng.normal(0.0, sigma)

        # Porównujemy odległość L2 z progiem, uwzględniając brzeg, i zwracamy jedynie bool.
        return bool(dist(self._template, query) <= effective_threshold)
