"""Kümeleme servisi (K-Means, Agglomerative, DBSCAN, Dendrogram)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from matplotlib.figure import Figure
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score

from ..core.exceptions import ValidationError
from .preparation import SCALERS, FeatureEncoder, ModelBundle, build_pipeline

SEED = 114
SILHOUETTE_SAMPLE = 3000
AGGLOMERATIVE_LIMIT = 10000
DENDROGRAM_LIMIT = 2000


@dataclass
class ClusterResult:
    summary: str
    labels: Optional[np.ndarray]
    figures: List[tuple]
    bundle: Optional[ModelBundle] = None
    table: Optional[pd.DataFrame] = None
    metrics: Dict[str, float] = field(default_factory=dict)


def _silhouette(X, labels) -> Optional[float]:
    mask = labels != -1
    if len(set(labels[mask])) < 2:
        return None
    sample = min(SILHOUETTE_SAMPLE, mask.sum())
    return float(silhouette_score(X[mask], labels[mask], sample_size=sample, random_state=SEED))


class ClusterService:
    def run(self, df: pd.DataFrame, method: str, x_columns: List[str], scaler: str,
            params: Dict[str, Any]) -> ClusterResult:
        encoder = FeatureEncoder()
        data = encoder.fit_transform(df, x_columns)
        X = SimpleImputer(strategy="median").fit_transform(data)
        scaler_cls = SCALERS[scaler][1]
        if scaler_cls is not None:
            X = scaler_cls().fit_transform(X)
        if len(X) < 5:
            raise ValidationError("Kümeleme için en az 5 satır gerekli.")

        if method == "Dendrogram":
            return self._dendrogram(X, params)

        figures: List[tuple] = []
        notes: List[str] = []
        if method in ("K-Means", "Agglomerative"):
            if method == "Agglomerative" and len(X) > AGGLOMERATIVE_LIMIT:
                raise ValidationError(f"Agglomerative en fazla {AGGLOMERATIVE_LIMIT} satırla çalışır. K-Means deneyin.")
            make = self._factory(method, params)
            if params.get("auto_k", True):
                k, fig = self._choose_k(X, make, method, params.get("max_k") or 10)
                figures.append(("k seçimi", fig))
                notes.append(f"Silhouette skoruna göre seçilen k = {k}")
            else:
                k = params.get("n_clusters") or 3
            model = make(k)
        elif method == "DBSCAN":
            model = DBSCAN(eps=params["eps"], min_samples=params["min_samples"])
        else:
            raise ValidationError(f"Bilinmeyen yöntem: {method}")

        labels = model.fit_predict(X)
        n_clusters = len(set(labels) - {-1})
        metrics = {"Küme sayısı": float(n_clusters)}
        if -1 in labels:
            metrics["Gürültü noktası"] = float((labels == -1).sum())
        sil = _silhouette(X, labels)
        if sil is not None:
            metrics["Silhouette"] = sil
        if method == "DBSCAN" and n_clusters == 0:
            notes.append("Hiç küme bulunamadı. eps'i büyütün ya da min. örneği küçültün.")

        figures.insert(0, ("Kümeler", self._scatter(X, labels, method)))
        profile = self._profile(df, x_columns, labels)

        bundle = None
        if hasattr(model, "predict"):
            bundle = ModelBundle(method, "clustering", build_pipeline(model, scaler), encoder)
            bundle.pipeline.fit(data.to_numpy())  # tahmin için pipeline'ı ham veriyle uyumlu kur
        lines = [f"Yöntem: {method}", f"Satır: {len(X)}  |  Özellik: {X.shape[1]}  |  Ölçekleme: {scaler}", ""]
        lines += [f"{k}: {v:.4f}" if isinstance(v, float) and not v.is_integer() else f"{k}: {int(v)}"
                  for k, v in metrics.items()]
        if sil is not None:
            lines.append("Silhouette: 1'e yakın = iyi ayrışmış kümeler, 0 civarı = iç içe kümeler.")
        lines += [""] + notes + ["", "Küme profilleri 'Tablo' sekmesinde (sayısal sütun ortalamaları)."]
        return ClusterResult("\n".join(l for l in lines if l is not None), labels, figures, bundle, profile, metrics)

    # ----------------------------------------------------------------------
    @staticmethod
    def _factory(method, params):
        if method == "K-Means":
            return lambda k: KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=SEED)
        linkage = params.get("linkage") or "ward"
        return lambda k: AgglomerativeClustering(n_clusters=k, linkage=linkage)

    @staticmethod
    def _choose_k(X, make, method, max_k):
        ks = list(range(2, max(3, min(max_k, len(X) - 1)) + 1))
        silhouettes, inertias = [], []
        for k in ks:
            model = make(k)
            labels = model.fit_predict(X)
            silhouettes.append(_silhouette(X, labels) or -1)
            if hasattr(model, "inertia_"):
                inertias.append(model.inertia_)
        best = ks[int(np.argmax(silhouettes))]
        fig = Figure(figsize=(10 if inertias else 6, 4), layout="constrained")
        axes = fig.subplots(1, 2 if inertias else 1)
        axes = np.atleast_1d(axes)
        axes[0].plot(ks, silhouettes, marker="o")
        axes[0].axvline(best, color="crimson", ls="--", label=f"seçilen k = {best}")
        axes[0].set(xlabel="k", ylabel="Silhouette", title="Silhouette skoru (yüksek iyi)")
        axes[0].legend()
        if inertias:
            axes[1].plot(ks, inertias, marker="o", color="darkorange")
            axes[1].set(xlabel="k", ylabel="WCSS", title="Dirsek (elbow) grafiği")
        for ax in axes:
            ax.grid(alpha=0.4)
        return best, fig

    @staticmethod
    def _scatter(X, labels, title) -> Figure:
        if X.shape[1] > 2:
            pca = PCA(n_components=2, random_state=SEED)
            coords = pca.fit_transform(X)
            explained = pca.explained_variance_ratio_.sum() * 100
            xlabel, ylabel = "PC1", "PC2"
            title = f"{title} (PCA ile 2B, varyansın %{explained:.0f}'i)"
        elif X.shape[1] == 2:
            coords, xlabel, ylabel = X, "Özellik 1", "Özellik 2"
        else:
            coords = np.column_stack([X[:, 0], np.zeros(len(X))])
            xlabel, ylabel = "Özellik 1", ""
        fig = Figure(figsize=(7, 5.5), layout="constrained")
        ax = fig.add_subplot(111)
        for label in sorted(set(labels)):
            mask = labels == label
            if label == -1:
                ax.scatter(coords[mask, 0], coords[mask, 1], c="black", s=12, marker="x", label="Gürültü")
            else:
                ax.scatter(coords[mask, 0], coords[mask, 1], s=22, alpha=0.75, label=f"Küme {label}")
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        ax.legend(fontsize=8, markerscale=1.2)
        ax.grid(alpha=0.3)
        return fig

    @staticmethod
    def _profile(df, x_columns, labels) -> pd.DataFrame:
        numeric = df[x_columns].select_dtypes("number")
        grouped = numeric.groupby(labels)
        profile = grouped.mean().round(3)
        profile.insert(0, "Adet", grouped.size())
        profile.insert(0, "Küme", ["Gürültü" if i == -1 else str(i) for i in profile.index])
        return profile.reset_index(drop=True)

    @staticmethod
    def _dendrogram(X, params) -> ClusterResult:
        note = ""
        if len(X) > DENDROGRAM_LIMIT:
            idx = np.random.default_rng(SEED).choice(len(X), DENDROGRAM_LIMIT, replace=False)
            X = X[idx]
            note = f"Okunurluk ve hız için rastgele {DENDROGRAM_LIMIT} satır kullanıldı."
        linkage = sch.linkage(X, method=params.get("linkage") or "ward")
        fig = Figure(figsize=(10, 5.5), layout="constrained")
        ax = fig.add_subplot(111)
        sch.dendrogram(linkage, ax=ax, truncate_mode="lastp", p=40, show_leaf_counts=True, color_threshold=None)
        ax.set(title="Dendrogram (son 40 birleşme)", xlabel="Küme (parantez içi: eleman sayısı)", ylabel="Uzaklık")
        summary = ("Dendrogram çizildi. Uzun dikey çizgilerin kesildiği yükseklik doğal küme sayısını gösterir.\n"
                   + note)
        return ClusterResult(summary, None, [("Dendrogram", fig)])
