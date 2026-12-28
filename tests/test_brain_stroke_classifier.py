"""Tests for the input formats and the bundled model."""
import socket

import numpy as np
import pandas as pd
import pytest

from BrainStrokeClassifier import BStClassifier


# The two patients from the README example, with one prediction for each row.
PATIENTS = np.array([[0, 67, 0, 1, 0, 228.69, 36.6],
                     [0, 58, 1, 0, 0, 87.96, 39.2]])
EXPECTED_PREDICTIONS = [1, 0]


@pytest.mark.parametrize("patients", [PATIENTS, pd.DataFrame(PATIENTS)])
def test_predicts_one_label_per_row(patients):
    assert BStClassifier(patients).tolist() == EXPECTED_PREDICTIONS


@pytest.mark.parametrize("patient", [PATIENTS[0], pd.Series(PATIENTS[0])])
def test_accepts_a_single_patient(patient):
    assert BStClassifier(patient).tolist() == EXPECTED_PREDICTIONS[:1]


@pytest.mark.parametrize("invalid_input", [
    PATIENTS[0, :6],
    PATIENTS[:, :6],
    PATIENTS.reshape(1, 2, 7),
    pd.Series(PATIENTS[0, :6]),
    pd.DataFrame(PATIENTS[:, :6]),
    [0, 67, 0, 1, 0, 228.69, 36.6],
])
def test_rejects_invalid_input(invalid_input):
    with pytest.raises(Exception):
        BStClassifier(invalid_input)


def test_predicts_without_network(monkeypatch):
    def block_connection(*args, **kwargs):
        raise AssertionError("The package tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", block_connection)

    assert BStClassifier(PATIENTS).tolist() == EXPECTED_PREDICTIONS
