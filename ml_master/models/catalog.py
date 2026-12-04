"""Uygulamadaki tüm modellerin tanımı.

Yeni model eklemek: bir ``ModelSpec`` oluşturup ``build_registry`` içinde kaydetmek.
"""
from __future__ import annotations

from typing import Any, Dict

from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import (ElasticNet, ElasticNetCV, Lasso, LassoCV, LinearRegression,
                                  LogisticRegression, Ridge, RidgeCV)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..core.exceptions import ValidationError
from ..utils.params import Kind, Param, parse_int_tuple
from .specs import ModelRegistry, ModelSpec, Task

SEED = 114
R, C, K = Task.REGRESSION, Task.CLASSIFICATION, Task.CLUSTERING


# --- Ortak parametre kalıpları ---------------------------------------------
def p_int(name, label, default, lo=1, hi=None, **kw):
    return Param(name, label, Kind.INT, default, min=lo, max=hi, **kw)


def p_float(name, label, default, lo=None, hi=None, **kw):
    return Param(name, label, Kind.FLOAT, default, min=lo, max=hi, **kw)


def p_choice(name, label, default, choices, **kw):
    return Param(name, label, Kind.CHOICE, default, choices=choices, **kw)


def t_list(name, label, default):
    return Param(name, label, Kind.LIST, default, help="Virgülle ayırın. 'None' sınırsız demektir.")


def t_multi(name, label, choices, default=None):
    return Param(name, label, Kind.MULTICHOICE, default or list(choices)[:2], choices=choices)


def _depth(value):
    """0 -> sınırsız (None)."""
    return None if not value else int(value)


MAX_DEPTH = p_int("max_depth", "Maks. derinlik (0 = sınırsız)", 0, lo=0)
KERNELS = ["rbf", "linear", "poly", "sigmoid"]


def _svm_params():
    return [
        p_choice("kernel", "Kernel", "rbf", KERNELS),
        p_float("C", "C (düzenlileştirme tersi)", 1.0, lo=1e-6),
        p_choice("gamma", "Gamma", "scale", ["scale", "auto"]),
        p_int("degree", "Derece", 3, lo=1, hi=10, visible_when={"kernel": ("poly",)}),
    ]


def _svm_tuning():
    return [t_list("C", "C", "0.1, 1, 10"), t_multi("kernel", "Kernel", KERNELS, ["rbf", "linear"]),
            t_multi("gamma", "Gamma", ["scale", "auto"], ["scale"])]


# --- MLP --------------------------------------------------------------------
ACTIVATIONS = [("relu", "ReLU"), ("tanh", "tanh"), ("logistic", "Sigmoid"), ("identity", "Doğrusal")]
SOLVERS = [("adam", "Adam"), ("sgd", "SGD"), ("lbfgs", "L-BFGS (küçük veri)")]


def _mlp_params():
    return [
        Param("hidden_layer_sizes", "Gizli katmanlar", Kind.TEXT, "64, 32",
              help="Her sayı bir katmandaki nöron sayısı. '64, 32' iki katman demektir."),
        p_choice("activation", "Aktivasyon", "relu", ACTIVATIONS),
        p_choice("solver", "Optimizasyon", "adam", SOLVERS),
        p_float("learning_rate_init", "Öğrenme oranı", 0.001, lo=1e-6, hi=1,
                visible_when={"solver": ("adam", "sgd")}),
        p_choice("learning_rate", "Öğrenme oranı planı", "constant", ["constant", "adaptive", "invscaling"],
                 visible_when={"solver": ("sgd",)}),
        p_float("alpha", "L2 düzenlileştirme (alpha)", 0.0001, lo=0),
        Param("batch_size", "Batch boyutu", Kind.TEXT, "auto", help="'auto' = min(200, satır sayısı)"),
        p_int("max_iter", "Maks. epoch", 500, lo=10, hi=10000),
        Param("early_stopping", "Erken durdurma (%10 doğrulama)", Kind.BOOL, False,
              help="Verinin %10'unu ayırır; skor 10 epoch iyileşmezse durur. Küçük veride kapalı tutun.", visible_when={"solver": ("adam", "sgd")}),
    ]


def _mlp_kwargs(v: Dict[str, Any]) -> Dict[str, Any]:
    batch = str(v.get("batch_size") or "auto").strip().lower()
    if batch != "auto":
        try:
            batch = int(batch)
        except ValueError as exc:
            raise ValidationError("Batch boyutu 'auto' ya da tam sayı olmalı.") from exc
    return dict(
        hidden_layer_sizes=parse_int_tuple(v.get("hidden_layer_sizes", "64"), "Gizli katmanlar"),
        activation=v.get("activation", "relu"), solver=v.get("solver", "adam"),
        learning_rate_init=v.get("learning_rate_init") or 0.001,
        learning_rate=v.get("learning_rate") or "constant",
        alpha=v.get("alpha", 0.0001), batch_size=batch, max_iter=v.get("max_iter", 300),
        early_stopping=bool(v.get("early_stopping")), n_iter_no_change=10, random_state=SEED,
    )


def _mlp_tuning():
    return [
        Param("hidden_layer_sizes", "Gizli katmanlar", Kind.TEXT, "64 | 128 | 64, 32",
              help="Seçenekleri '|' ile ayırın."),
        t_multi("activation", "Aktivasyon", ACTIVATIONS, ["relu", "tanh"]),
        t_list("alpha", "Alpha", "0.0001, 0.001, 0.01"),
        t_list("learning_rate_init", "Öğrenme oranı", "0.001, 0.01"),
    ]


def _mlp_grid(v: Dict[str, Any]) -> Dict[str, list]:
    grid = dict(v)
    text = grid.pop("hidden_layer_sizes", "") or ""
    grid["hidden_layer_sizes"] = [parse_int_tuple(part, "Gizli katmanlar") for part in text.split("|") if part.strip()]
    return grid


# --- KNN için k araması ----------------------------------------------------
def _knn_k_search(X, y, values, make_pipeline_fn, cv, scoring):
    """Verilen k değerleri için çapraz doğrulama skoru hesaplar, en iyi k'yı seçer."""
    from sklearn.model_selection import cross_val_score
    from matplotlib.figure import Figure

    if not values.get("search_k"):
        return values, []
    k_values = sorted({int(k) for k in values.get("k_values") or [] if int(k) > 0})
    if len(k_values) < 2:
        raise ValidationError("k araması için en az iki k değeri girin (ör. 1, 3, 5, 7).")
    estimator_cls = KNeighborsClassifier if scoring == "accuracy" else KNeighborsRegressor
    scores = []
    for k in k_values:
        model = estimator_cls(n_neighbors=k, weights=values["weights"], metric=values["metric"])
        scores.append(cross_val_score(make_pipeline_fn(model), X, y, cv=cv, scoring=scoring).mean())
    best = k_values[max(range(len(scores)), key=scores.__getitem__)]
    fig = Figure(figsize=(7, 4.5), layout="constrained")
    ax = fig.add_subplot(111)
    ax.plot(k_values, scores, marker="o")
    ax.scatter([best], [max(scores)], color="crimson", s=120, zorder=5, label=f"en iyi k = {best}")
    ax.set(xlabel="k", ylabel=f"CV {scoring}", title="k değerine göre doğrulama skoru")
    ax.legend()
    ax.grid(alpha=0.4)
    return {**values, "n_neighbors": best}, [("k araması", fig)]


def _knn_params(default_metric="minkowski"):
    return [
        p_int("n_neighbors", "Komşu sayısı (k)", 5, lo=1),
        p_choice("weights", "Ağırlık", "uniform", [("uniform", "Eşit"), ("distance", "Uzaklığa göre")]),
        p_choice("metric", "Uzaklık", default_metric, ["minkowski", "euclidean", "manhattan", "cosine"]),
        Param("search_k", "En iyi k'yı ara (CV)", Kind.BOOL, False),
        Param("k_values", "Denenecek k değerleri", Kind.LIST, "1, 3, 5, 7, 9, 11, 15",
              visible_when={"search_k": (True,)}),
    ]


def _knn_tuning():
    return [t_list("n_neighbors", "k", "3, 5, 7, 9"),
            t_multi("weights", "Ağırlık", ["uniform", "distance"], ["uniform", "distance"]),
            t_multi("metric", "Uzaklık", ["minkowski", "euclidean", "manhattan", "cosine"], ["minkowski", "manhattan"])]


def _tree_tuning(criteria):
    return [t_multi("criterion", "Kriter", criteria, criteria[:2]),
            t_list("max_depth", "Maks. derinlik", "5, 10, None"),
            t_list("min_samples_split", "Min. bölünme örneği", "2, 5, 10")]


# --- İsteğe bağlı kütüphaneler (lazy import) --------------------------------
def _xgb(cls_name):
    def factory(v):
        import xgboost
        return getattr(xgboost, cls_name)(n_estimators=v["n_estimators"], learning_rate=v["learning_rate"],
                                          max_depth=v["max_depth"], random_state=SEED, n_jobs=-1)
    return factory


def _catboost(cls_name):
    def factory(v):
        import catboost
        return getattr(catboost, cls_name)(iterations=v["iterations"], learning_rate=v["learning_rate"],
                                           depth=v["depth"], verbose=False, random_state=SEED)
    return factory


def _tabpfn(cls_name):
    def factory(v):
        import tabpfn
        return getattr(tabpfn, cls_name)()
    return factory


def _boosting_params():
    return [p_int("n_estimators", "Ağaç sayısı", 200), p_float("learning_rate", "Öğrenme oranı", 0.1, lo=1e-4, hi=1),
            p_int("max_depth", "Maks. derinlik", 3, lo=1)]


def _boosting_tuning():
    return [t_list("n_estimators", "Ağaç sayısı", "100, 300"), t_list("learning_rate", "Öğrenme oranı", "0.03, 0.1"),
            t_list("max_depth", "Maks. derinlik", "3, 5")]


def _catboost_params():
    return [p_int("iterations", "İterasyon", 500), p_float("learning_rate", "Öğrenme oranı", 0.05, lo=1e-4, hi=1),
            p_int("depth", "Derinlik", 6, lo=1, hi=16)]


TABPFN_NOTE = "Önceden eğitilmiş tablo modeli. Küçük/orta veri (≲10.000 satır) için. İlk çalıştırmada ağırlıkları indirir."


def build_registry() -> ModelRegistry:
    reg = ModelRegistry()
    add = reg.register

    # ---------------- Regresyon ----------------
    add(ModelSpec("Lineer Regresyon", R, lambda v: LinearRegression(),
                  description="Temel doğrusal model. Katsayılar yorumlanabilir."))
    add(ModelSpec("Polinom Regresyon", R,
                  lambda v: make_pipeline(PolynomialFeatures(degree=v["degree"], include_bias=False), LinearRegression()),
                  [p_int("degree", "Derece", 2, lo=1, hi=6)],
                  description="Özelliklerin kuvvetlerini ve çarpımlarını ekleyerek eğrisel ilişki yakalar."))
    add(ModelSpec("Ridge", R, lambda v: Ridge(alpha=v["alpha"], random_state=SEED),
                  [p_float("alpha", "Alpha", 1.0, lo=0)],
                  [t_list("alpha", "Alpha", "0.01, 0.1, 1, 10, 100"),
                   t_multi("solver", "Solver", ["auto", "svd", "cholesky", "lsqr", "sag"], ["auto"])],
                  description="L2 cezalı doğrusal regresyon. Çoklu doğrusallıkta kararlıdır."))
    add(ModelSpec("RidgeCV", R, lambda v: RidgeCV(alphas=(0.01, 0.1, 1, 10, 100)),
                  description="Alpha'yı çapraz doğrulamayla kendisi seçer."))
    add(ModelSpec("Lasso", R, lambda v: Lasso(alpha=v["alpha"], random_state=SEED, max_iter=5000),
                  [p_float("alpha", "Alpha", 1.0, lo=0)], [t_list("alpha", "Alpha", "0.001, 0.01, 0.1, 1")],
                  description="L1 cezalı regresyon. Gereksiz özelliklerin katsayısını sıfırlar."))
    add(ModelSpec("LassoCV", R, lambda v: LassoCV(cv=5, random_state=SEED, max_iter=5000),
                  description="Alpha'yı çapraz doğrulamayla seçen Lasso."))
    add(ModelSpec("ElasticNet", R,
                  lambda v: ElasticNet(alpha=v["alpha"], l1_ratio=v["l1_ratio"], random_state=SEED, max_iter=5000),
                  [p_float("alpha", "Alpha", 1.0, lo=0), p_float("l1_ratio", "L1 oranı", 0.5, lo=0, hi=1)],
                  [t_list("alpha", "Alpha", "0.01, 0.1, 1"), t_list("l1_ratio", "L1 oranı", "0.2, 0.5, 0.8")],
                  description="L1 ve L2 cezasının karışımı."))
    add(ModelSpec("ElasticNetCV", R, lambda v: ElasticNetCV(cv=5, random_state=SEED, max_iter=5000),
                  description="Alpha ve L1 oranını çapraz doğrulamayla seçer."))
    add(ModelSpec("SVR", R, lambda v: SVR(kernel=v["kernel"], C=v["C"], gamma=v["gamma"], degree=v.get("degree") or 3),
                  _svm_params(), _svm_tuning(), description="Destek vektör regresyonu. Ölçekleme önemlidir."))
    add(ModelSpec("KNN Regressor", R,
                  lambda v: KNeighborsRegressor(n_neighbors=v["n_neighbors"], weights=v["weights"], metric=v["metric"]),
                  _knn_params(), _knn_tuning(), description="En yakın k komşunun ortalaması.",
                  pre_fit=_knn_k_search))
    add(ModelSpec("Decision Tree Regressor", R,
                  lambda v: DecisionTreeRegressor(max_depth=_depth(v["max_depth"]), min_samples_split=v["min_samples_split"],
                                                  random_state=SEED),
                  [MAX_DEPTH, p_int("min_samples_split", "Min. bölünme örneği", 2, lo=2)],
                  _tree_tuning(["squared_error", "friedman_mse", "absolute_error"]),
                  description="Kurallarla tahmin yapan tek ağaç. Derinlik sınırlanmazsa ezberler."))
    add(ModelSpec("Random Forest Regressor", R,
                  lambda v: RandomForestRegressor(n_estimators=v["n_estimators"], max_depth=_depth(v["max_depth"]),
                                                  random_state=SEED, n_jobs=-1),
                  [p_int("n_estimators", "Ağaç sayısı", 200), MAX_DEPTH],
                  [t_list("n_estimators", "Ağaç sayısı", "100, 200"), t_list("max_depth", "Maks. derinlik", "10, 20, None"),
                   t_list("min_samples_split", "Min. bölünme örneği", "2, 5")],
                  description="Ağaç topluluğu. Çoğu tablo verisinde güçlü bir başlangıç."))
    add(ModelSpec("Gradient Boosting Regressor", R,
                  lambda v: GradientBoostingRegressor(n_estimators=v["n_estimators"], learning_rate=v["learning_rate"],
                                                      max_depth=v["max_depth"], random_state=SEED),
                  _boosting_params(), _boosting_tuning(), description="Ağaçları sırayla, hataları düzelterek ekler."))
    add(ModelSpec("XGB Regressor", R, _xgb("XGBRegressor"), _boosting_params(), _boosting_tuning(),
                  description="Hızlı gradient boosting.", requires="xgboost"))
    add(ModelSpec("CatBoost Regressor", R, _catboost("CatBoostRegressor"), _catboost_params(),
                  description="Kategorik veride güçlü gradient boosting.", requires="catboost"))
    add(ModelSpec("TabPFN Regressor", R, _tabpfn("TabPFNRegressor"), description=TABPFN_NOTE, requires="tabpfn"))
    add(ModelSpec("MLP Regressor", R, lambda v: MLPRegressor(**_mlp_kwargs(v)), _mlp_params(), _mlp_tuning(),
                  description="Çok katmanlı yapay sinir ağı. Ölçekleme açık olmalı.", grid_adapter=_mlp_grid))

    # ---------------- Sınıflandırma ----------------
    add(ModelSpec("Lojistik Regresyon", C,
                  lambda v: LogisticRegression(C=v["C"], max_iter=v["max_iter"], random_state=SEED),
                  [p_float("C", "C (düzenlileştirme tersi)", 1.0, lo=1e-6), p_int("max_iter", "Maks. iterasyon", 1000, lo=50)],
                  [t_list("C", "C", "0.01, 0.1, 1, 10")],
                  description="Doğrusal sınıflandırıcı. Olasılık üretir, katsayıları yorumlanabilir."))
    add(ModelSpec("KNN Classifier", C,
                  lambda v: KNeighborsClassifier(n_neighbors=v["n_neighbors"], weights=v["weights"], metric=v["metric"]),
                  _knn_params(), _knn_tuning(), description="En yakın k komşunun çoğunluk sınıfı.",
                  pre_fit=_knn_k_search))
    add(ModelSpec("SVC", C,
                  lambda v: SVC(kernel=v["kernel"], C=v["C"], gamma=v["gamma"], degree=v.get("degree") or 3,
                                probability=True, random_state=SEED),
                  _svm_params(), _svm_tuning(), description="Destek vektör makinesi. Ölçekleme önemlidir."))
    add(ModelSpec("Naive Bayes", C, lambda v: GaussianNB(), description="Hızlı, olasılık tabanlı temel model."))
    add(ModelSpec("Decision Tree Classifier", C,
                  lambda v: DecisionTreeClassifier(criterion=v["criterion"], max_depth=_depth(v["max_depth"]),
                                                   min_samples_split=v["min_samples_split"], random_state=SEED),
                  [p_choice("criterion", "Kriter", "gini", ["gini", "entropy", "log_loss"]), MAX_DEPTH,
                   p_int("min_samples_split", "Min. bölünme örneği", 2, lo=2)],
                  _tree_tuning(["gini", "entropy", "log_loss"]),
                  description="Kurallarla sınıflandıran tek ağaç."))
    add(ModelSpec("Random Forest Classifier", C,
                  lambda v: RandomForestClassifier(n_estimators=v["n_estimators"], criterion=v["criterion"],
                                                   max_depth=_depth(v["max_depth"]), random_state=SEED, n_jobs=-1),
                  [p_int("n_estimators", "Ağaç sayısı", 200), p_choice("criterion", "Kriter", "gini", ["gini", "entropy", "log_loss"]),
                   MAX_DEPTH],
                  [t_list("n_estimators", "Ağaç sayısı", "100, 300"), t_multi("criterion", "Kriter", ["gini", "entropy"]),
                   t_list("max_depth", "Maks. derinlik", "10, 20, None"),
                   t_multi("max_features", "Maks. özellik", ["sqrt", "log2", None], ["sqrt"])],
                  description="Ağaç topluluğu. Çoğu tablo verisinde güçlü bir başlangıç."))
    add(ModelSpec("Gradient Boosting Classifier", C,
                  lambda v: GradientBoostingClassifier(n_estimators=v["n_estimators"], learning_rate=v["learning_rate"],
                                                       max_depth=v["max_depth"], random_state=SEED),
                  _boosting_params(), _boosting_tuning(), description="Ağaçları sırayla, hataları düzelterek ekler."))
    add(ModelSpec("XGB Classifier", C, _xgb("XGBClassifier"), _boosting_params(), _boosting_tuning(),
                  description="Hızlı gradient boosting.", requires="xgboost"))
    add(ModelSpec("CatBoost Classifier", C, _catboost("CatBoostClassifier"), _catboost_params(),
                  description="Kategorik veride güçlü gradient boosting.", requires="catboost"))
    add(ModelSpec("TabPFN Classifier", C, _tabpfn("TabPFNClassifier"), description=TABPFN_NOTE, requires="tabpfn"))
    add(ModelSpec("MLP Classifier", C, lambda v: MLPClassifier(**_mlp_kwargs(v)), _mlp_params(), _mlp_tuning(),
                  description="Çok katmanlı yapay sinir ağı. Ölçekleme açık olmalı.", grid_adapter=_mlp_grid))

    # ---------------- Kümeleme (eğitimi clustering.py yapar) ----------------
    auto_k = [Param("auto_k", "Küme sayısını otomatik seç (silhouette)", Kind.BOOL, True),
              p_int("n_clusters", "Küme sayısı", 3, lo=2, hi=50, visible_when={"auto_k": (False,)}),
              p_int("max_k", "Denenecek en büyük k", 10, lo=3, hi=30, visible_when={"auto_k": (True,)})]
    add(ModelSpec("K-Means", K, lambda v: None, auto_k,
                  description="Merkezlere uzaklığa göre küreye yakın kümeler bulur."))
    add(ModelSpec("Agglomerative", K, lambda v: None,
                  auto_k + [p_choice("linkage", "Bağlantı", "ward", ["ward", "complete", "average", "single"])],
                  description="Hiyerarşik, aşağıdan yukarı birleştirme. Büyük veride yavaştır."))
    add(ModelSpec("DBSCAN", K, lambda v: None,
                  [p_float("eps", "Eps (komşuluk yarıçapı)", 0.5, lo=1e-6),
                   p_int("min_samples", "Min. örnek", 5, lo=1)],
                  description="Yoğunluğa dayalı. Küme sayısı vermeden çalışır ve gürültüyü ayırır. Ölçekli veride eps ≈ 0.3-1."))
    add(ModelSpec("Dendrogram", K, lambda v: None,
                  [p_choice("linkage", "Bağlantı", "ward", ["ward", "complete", "average", "single"])],
                  description="Hiyerarşik birleşme ağacını çizer. Küme sayısına karar vermek için kullanışlı."))
    return reg
