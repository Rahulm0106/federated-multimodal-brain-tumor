import matplotlib
matplotlib.use("Agg")  # headless backend for tests

from flwr.common import Status, Code, EvaluateRes, ndarrays_to_parameters

from src.server.strategy import MultimodalFedAvg


class FakeClientProxy:
    """Minimal stand-in for flwr's ClientProxy — the strategy only reads `.cid`."""

    def __init__(self, cid: str):
        self.cid = cid


def test_learning_curve_filename_contains_head(tmp_path):
    config = {
        "fl": {"num_clients": 2, "learning_curve_dir": str(tmp_path)},
        "client": {"local_classifier": "torch_mlp"},
    }

    strategy = MultimodalFedAvg(
        num_clients=2,
        initial_parameters=ndarrays_to_parameters([]),
        config=config,
        min_fit_clients=1,
        min_available_clients=1,
    )

    status = Status(code=Code.OK, message="")
    results = [
        # cid "0" -> CT client (first half), cid "1" -> MRI client (second half)
        (FakeClientProxy("0"), EvaluateRes(status=status, loss=0.1, num_examples=10, metrics={"val_accuracy": 0.9})),
        (FakeClientProxy("1"), EvaluateRes(status=status, loss=0.2, num_examples=10, metrics={"val_accuracy": 0.8})),
    ]

    strategy.aggregate_evaluate(server_round=1, results=results, failures=[])

    names = [f.name for f in tmp_path.iterdir()]
    assert any(n.startswith("metrics_torch_mlp_") and n.endswith(".json") for n in names), names
    assert any(n.startswith("learning_curve_torch_mlp_") and n.endswith(".png") for n in names), names
