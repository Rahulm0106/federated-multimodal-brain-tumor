import torch

from src.models.local_heads import (
    RandomForestHead,
    DecisionTreeHead,
    SklearnMLPHead,
    TorchClassifier,
    create_head,
)


def _make_dummy_data(n=100, dim=16):
    torch.manual_seed(0)
    X = torch.randn(n, dim)
    # synthetic labels: simple linear separable
    w = torch.randn(dim)
    logits = X @ w
    y = (logits > 0).long()
    return X, y


def test_sklearn_heads_fit_predict():
    X, y = _make_dummy_data(n=100, dim=16)

    # RandomForest
    rf = RandomForestHead(n_estimators=3, max_depth=3)
    rf.fit(X, y)
    proba = rf.predict(X)
    assert proba.shape[0] == X.shape[0]
    preds = rf.predict_class(X)
    assert preds.shape[0] == X.shape[0]

    # Decision Tree
    dt = DecisionTreeHead(max_depth=3)
    dt.fit(X, y)
    preds = dt.predict_class(X)
    assert preds.shape[0] == X.shape[0]

    # Sklearn MLP
    mlp = SklearnMLPHead(hidden_layer_sizes=(32,), max_iter=100)
    mlp.fit(X, y)
    preds = mlp.predict_class(X)
    assert preds.shape[0] == X.shape[0]


def test_torch_classifier_forward_predict():
    X, y = _make_dummy_data(n=80, dim=16)

    head = TorchClassifier(in_features=16, hidden_sizes=(32,), num_classes=2)
    head.fit(X, y)  # no-op: training happens in the FL client loop, not here
    logits = head(X)
    assert logits.shape == (80, 2)

    preds = head.predict_class(X)
    assert preds.shape[0] == X.shape[0]


def test_create_head_factory_returns_correct_type():
    # Random Forest
    h = create_head("random_forest", in_features=16, cfg={"rf_n_estimators": 3, "rf_max_depth": 3})
    assert isinstance(h, RandomForestHead)

    # Decision Tree
    h = create_head("decision_tree", in_features=16, cfg={"dt_max_depth": 4})
    assert isinstance(h, DecisionTreeHead)

    # Sklearn MLP (config key is "mlp")
    h = create_head("mlp", in_features=16, cfg={"mlp_hidden": (16,), "mlp_max_iter": 10})
    assert isinstance(h, SklearnMLPHead)

    # Torch MLP head (trainable end-to-end with the shared backbone)
    h = create_head("torch_mlp", in_features=16, cfg={})
    assert isinstance(h, TorchClassifier)


def test_create_head_unknown_raises():
    import pytest

    with pytest.raises(ValueError):
        create_head("not_a_real_head", in_features=16)
