"""Model tanımları (ModelSpec) ve kayıt defteri (Registry + Factory)."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from ..utils.params import Param


class Task(str, Enum):
    REGRESSION = "regression"
    CLASSIFICATION = "classification"
    CLUSTERING = "clustering"

    @property
    def label(self) -> str:
        return {"regression": "Regresyon", "classification": "Sınıflandırma", "clustering": "Kümeleme"}[self.value]


@dataclass
class ModelSpec:
    """Bir modelin arayüz ve eğitim için gereken tüm bilgisi.

    ``factory`` form değerlerinden kurulmuş bir estimator döner (Factory Method).
    ``tuning`` hiperparametre araması için düzenlenebilir ızgarayı tanımlar.
    """
    name: str
    task: Task
    factory: Callable[[Dict[str, Any]], Any]
    params: List[Param] = field(default_factory=list)
    tuning: List[Param] = field(default_factory=list)
    description: str = ""
    requires: Optional[str] = None  # isteğe bağlı paket adı (xgboost, catboost, tabpfn)
    #: Izgara değerlerini estimator parametrelerine çeviren isteğe bağlı fonksiyon
    grid_adapter: Optional[Callable[[Dict[str, Any]], Dict[str, list]]] = None
    #: Eğitimden önce çalışan isteğe bağlı kanca (ör. KNN için k araması)
    pre_fit: Optional[Callable[..., Any]] = None

    @property
    def available(self) -> bool:
        return self.requires is None or importlib.util.find_spec(self.requires) is not None

    @property
    def supports_tuning(self) -> bool:
        return bool(self.tuning)

    def build(self, values: Dict[str, Any]):
        return self.factory(values)

    def build_grid(self, values: Dict[str, Any]) -> Dict[str, list]:
        grid = self.grid_adapter(values) if self.grid_adapter else dict(values)
        return {k: v for k, v in grid.items() if v not in (None, [], ())}


class ModelRegistry:
    def __init__(self) -> None:
        self._specs: Dict[str, ModelSpec] = {}

    def register(self, spec: ModelSpec) -> None:
        self._specs[spec.name] = spec

    def get(self, name: str) -> ModelSpec:
        return self._specs[name]

    def for_task(self, task: Task, include_unavailable: bool = False) -> List[ModelSpec]:
        return [s for s in self._specs.values()
                if s.task == task and (include_unavailable or s.available)]

    def unavailable(self, task: Task) -> List[ModelSpec]:
        return [s for s in self._specs.values() if s.task == task and not s.available]
