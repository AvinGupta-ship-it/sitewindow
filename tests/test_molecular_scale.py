"""Molecular-channel absolute scale (manual C1): per-area isotherms and the model selection."""

import numpy as np
import pandas as pd
import pytest

from sitewindow.theory import molecular_scale as ms
from sitewindow.theory.entropy import ConstantEntropy, HarmonicOscillatorEntropy
from sitewindow.theory.selection import (
    model_set_selected_first,
    selected_areal_density,
    selected_entropy,
)


def test_per_area_isotherm_is_monotone_and_excess_below_absolute():
    P = np.array([1.0, 5.0, 20.0, 50.0])
    a, e = ms.per_area_isotherm(-0.056, 77.0, P, ConstantEntropy(), 6.4)
    assert np.all(np.diff(a) > 0) and np.all(e < a) and a[-1] < 6.4
    a298, e298 = ms.per_area_isotherm(-0.058, 298.15, P, ConstantEntropy(), 6.4)
    assert a298[-1] < a[0] * 2 and np.all(e298 <= a298)
    assert abs(ms.COMMENSURATE_MONOLAYER_NM2 - 6.36) < 0.01
    assert ms.excess_per_nm2(np.array([8.0]), 800.0)[0] == pytest.approx(
        6.02, rel=0.01
    )  # 8 mol/kg on 800 m2/g


def test_selection_prefers_the_model_with_the_smallest_out_of_fit_misfit():
    rows = []
    for model, room in (("constant", 0.3), ("harmonic_oscillator", 0.2), ("two_d_gas", 0.8)):
        for pset, ns, cryo in (("a", 12.0, 0.2), ("b", 6.3, 0.05)):
            rows.append(
                {
                    "entropy_model": model,
                    "parameter_set": pset,
                    "areal_density_nm2": ns,
                    "rms_log10_cryogenic": cryo,
                    "rms_log10_room": room,
                    "rms_log10_intermediate": np.nan,
                    "n_intermediate": 0,
                    "bias_log10_room": -room,
                    "shape_log10_misfit": -0.1,
                }
            )
    sel = ms.select_model(pd.DataFrame(rows))
    assert (
        sel["entropy_model"] == "harmonic_oscillator"
        and sel["areal_density_set"] == "b"
        and sel["areal_density_nm2"] == 6.3
    )
    assert sel["sets_exceeding_dense_monolayer"] == ["a"]


def test_selection_reader_falls_back_to_the_baseline(tmp_path):
    missing = tmp_path / "none.yaml"
    assert (
        isinstance(selected_entropy(missing), ConstantEntropy)
        and selected_areal_density(missing) == 10.0
    )
    f = tmp_path / "sel.yaml"
    f.write_text("entropy_model: harmonic_oscillator\nareal_density_nm2: 6.37\n")
    assert (
        isinstance(selected_entropy(f), HarmonicOscillatorEntropy)
        and selected_areal_density(f) == 6.37
    )
    assert (
        model_set_selected_first(f)[0].name == "harmonic_oscillator"
        and len(model_set_selected_first(f)) == 3
    )
