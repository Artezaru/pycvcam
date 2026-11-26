"""
pycvcam - Python Computer Vision Cameras Operations and Models.
Copyright (C) 2026 Artezaru, artezaru.github@proton.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import pytest
import numpy
import pycvcam
from pycvcam.core import extrinsic, intrinsic

distortion = pycvcam.ZernikeDistortion(parameters=[0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
mask = [True, False, True, False, True, False]


def test_instantiation():
    masked = pycvcam.TransformMasked(distortion, mask)
    assert isinstance(masked, pycvcam.TransformMasked)
    assert masked.input_dim == distortion.input_dim
    assert masked.output_dim == distortion.output_dim
    assert masked.n_params == sum(mask)
    numpy.testing.assert_array_equal(
        masked.parameters,
        numpy.array([p for p, m in zip(distortion.parameters, mask) if m]),
    )


def test_update_parameters():
    masked = pycvcam.TransformMasked(distortion, mask)
    new_params = numpy.arange(masked.n_params)
    masked.parameters = new_params
    assert numpy.array_equal(masked.parameters, new_params)
    assert numpy.array_equal(
        distortion.parameters[mask],
        new_params,
    )


def test_transform():
    masked = pycvcam.TransformMasked(distortion, mask)
    points = numpy.array([[0.1, 0.2], [0.3, 0.4]])
    result = masked.transform(points).x
    assert result.shape == points.shape
    # Compare with the full distortion transform to ensure masked parameters are applied correctly
    full_result = distortion.transform(points).x
    assert numpy.allclose(result, full_result)


def test_jacobian():
    masked = pycvcam.TransformMasked(distortion, mask)
    points = numpy.array([[0.1, 0.2], [0.3, 0.4]])
    result = masked.transform(points, dx=True, dp=True)
    assert result.jacobian_dx.shape == (2, 2, 2)  # ∂output/∂input
    assert result.jacobian_dp.shape == (2, 2, masked.n_params)  # ∂output/∂params
    # Compare with the full distortion Jacobian to ensure masked parameters are applied correctly
    full_result = distortion.transform(points, dx=True, dp=True)
    assert numpy.allclose(result.jacobian_dx, full_result.jacobian_dx)
    assert numpy.allclose(result.jacobian_dp, full_result.jacobian_dp[..., mask])


def test_from_to_json(tmp_path):
    masked = pycvcam.TransformMasked(distortion, mask)
    json_path = tmp_path / "masked_transform.json"
    masked.to_json(json_path)
    loaded_masked = pycvcam.TransformMasked.from_json(json_path)
    assert isinstance(loaded_masked, pycvcam.TransformMasked)
    assert loaded_masked.input_dim == masked.input_dim
    assert loaded_masked.output_dim == masked.output_dim
    assert loaded_masked.n_params == masked.n_params
    numpy.testing.assert_array_equal(loaded_masked.parameters, masked.parameters)
