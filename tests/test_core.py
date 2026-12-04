import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from ml_master.core import DataStore, ValidationError
from ml_master.feature_engineering import get
from ml_master.feature_engineering.operations import ManualBinningOperation
from ml_master.hypothesis import HypothesisTester
from ml_master.models import ClusterService, TrainConfig, Trainer, build_registry
from ml_master.preprocessing import cleaning
from ml_master.preprocessing.query import Query, run_query
from ml_master.visualization import PLOT_TYPES, PlotSpec, render


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(0, 1, n)
    return pd.DataFrame({
        "x": x,
        "z": rng.normal(5, 2, n),
        "y": 3 * x + rng.normal(0, 0.3, n),
        "label": np.where(x > 0, "pos", "neg"),
        "group": rng.choice(["a", "b", "c"], n),
    })


def test_store_undo_and_observer(df):
    store, events = DataStore(), []
    store.subscribe(events.append)
    store.load(df)
    store.apply(lambda d: d.drop(columns=["z"]), "drop z")
    assert "z" not in store.df.columns
    assert store.undo() == "drop z"
    assert "z" in store.df.columns
    assert [e.kind.value for e in events] == ["loaded", "changed", "undone"]


def test_cleaning_is_pure(df):
    df.loc[0, "x"] = np.nan
    filled = cleaning.fill_missing(df, "median")
    assert df["x"].isna().sum() == 1 and filled["x"].isna().sum() == 0


def test_query_operator_equals(df):
    result = run_query(df, Query(filter_column="label", filter_operator="=", filter_value="pos"))
    assert (result["label"] == "pos").all()


def test_binning_requires_contiguous_ranges():
    with pytest.raises(ValidationError):
        ManualBinningOperation.build_edges([{"start": "0", "end": "10", "label": "a"},
                                            {"start": "20", "end": "+", "label": "b"}])
    edges, labels = ManualBinningOperation.build_edges([{"start": "-", "end": "0", "label": "a"},
                                                        {"start": "0", "end": "+", "label": "b"}])
    assert edges[0] == -np.inf and edges[-1] == np.inf and labels == ["a", "b"]


def test_rolling_no_longer_touches_binning_state(df):
    # Eski kodda rolling fonksiyonu binning koduna taşıyordu ve hata veriyordu
    out = get("Kayan pencere").apply(df, {"column": "x", "window": 3, "stat": "mean"}, "x_roll")
    assert "x_roll" in out.columns


def test_hypothesis_pairs_rows(df):
    df.loc[:10, "y"] = np.nan  # eski kod sütunları ayrı ayrı dropna yapıyordu
    result = HypothesisTester().run(df, "x", "y")
    assert result.significant


@pytest.mark.parametrize("plot", PLOT_TYPES, ids=lambda p: p.name)
def test_plot_types_have_params(plot, df):
    assert plot.params(df)


def test_render_scatter(df):
    fig = render(df, PlotSpec("Saçılım (scatter)", {"x": "x", "y": "y", "hue": "group"}))
    assert fig.axes


@pytest.mark.parametrize("name,target", [("MLP Classifier", "label"), ("MLP Regressor", "y"),
                                         ("Random Forest Classifier", "label"), ("Ridge", "y")])
def test_training_and_bundle_predict(df, name, target):
    spec = build_registry().get(name)
    result = Trainer(spec).train(df, TrainConfig(["x", "z", "group"], target))
    preds = result.bundle.predict(df.head(5))
    assert len(preds) == 5
    if target == "label":
        assert set(preds) <= {"pos", "neg"}


def test_mlp_tuning(df):
    spec = build_registry().get("MLP Classifier")
    config = TrainConfig(["x", "z"], "label", mode="tuning", search="random", n_iter=2,
                         grid={"hidden_layer_sizes": "16 | 16, 8", "activation": ["relu"], "alpha": [0.001]})
    result = Trainer(spec).train(df, config)
    assert result.table is not None and len(result.table) == 2


def test_kmeans_auto_k(df):
    result = ClusterService().run(df, "K-Means", ["x", "z"], "standard", {"auto_k": True, "max_k": 5})
    assert result.labels is not None and len(result.labels) == len(df)
