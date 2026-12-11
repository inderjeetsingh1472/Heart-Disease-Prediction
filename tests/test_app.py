"""Tests use random placeholder rows, so they check the code, not accuracy."""
import numpy as np
import pandas as pd
import pytest

from app import create_app
from features import CATEGORICAL, COLUMNS, NUMERIC
from train import load_data, train


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    rng = np.random.default_rng(0)
    rows = {n: rng.integers(low, high + 1, 120) for n, (_, low, high, _) in NUMERIC.items()}
    rows |= {n: rng.choice(list(c), 120) for n, (_, c) in CATEGORICAL.items()}
    rows["num"] = rng.integers(0, 5, 120)
    frame = pd.DataFrame(rows)[COLUMNS].astype(object)
    frame.loc[0, ["ca", "thal"]] = "?"
    path = tmp_path_factory.mktemp("data") / "sample.data"
    frame.to_csv(path, header=False, index=False)
    model, _ = train(*load_data(path))
    return create_app(model).test_client()


def valid_form():
    form = {n: str(low) for n, (_, low, _, _) in NUMERIC.items()}
    return form | {n: str(next(iter(c))) for n, (_, c) in CATEGORICAL.items()}


def test_page_loads(client):
    assert client.get("/").status_code == 200


def test_prediction(client):
    assert b"Model score" in client.post("/", data=valid_form()).data


def test_optional_fields_can_be_blank(client):
    form = valid_form() | {"ca": "", "thal": ""}
    assert b"Model score" in client.post("/", data=form).data


@pytest.mark.parametrize("bad", [{"age": "abc"}, {"age": "500"}, {"age": "nan"}, {"cp": "9"}])
def test_bad_input_is_rejected(client, bad):
    page = client.post("/", data=valid_form() | bad).data
    assert b'role="alert"' in page and b"Model score" not in page
