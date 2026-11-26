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

extrinsic = pycvcam.Cv2Extrinsic(parameters=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
distortion = pycvcam.ZernikeDistortion(parameters=[0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
intrinsic = pycvcam.Cv2Intrinsic(parameters=[1000, 1000, 500, 500])


def test_instantiation():
    composed = pycvcam.TransformComposition([extrinsic, distortion, intrinsic])
    assert isinstance(composed, pycvcam.TransformComposition)
    assert composed.input_dim == extrinsic.input_dim
    assert composed.output_dim == intrinsic.output_dim
    assert (
        composed.n_params
        == extrinsic.n_params + distortion.n_params + intrinsic.n_params
    )
    numpy.testing.assert_array_equal(
        composed.parameters,
        numpy.concatenate(
            [extrinsic.parameters, distortion.parameters, intrinsic.parameters]
        ),
    )


def test_update_parameters():
    composed = pycvcam.TransformComposition([extrinsic, distortion, intrinsic])
    new_params = numpy.arange(composed.n_params)
    composed.parameters = new_params
    assert numpy.array_equal(composed.parameters, new_params)
    assert numpy.array_equal(extrinsic.parameters, new_params[: extrinsic.n_params])
    assert numpy.array_equal(
        distortion.parameters,
        new_params[extrinsic.n_params : extrinsic.n_params + distortion.n_params],
    )
    assert numpy.array_equal(
        intrinsic.parameters,
        new_params[extrinsic.n_params + distortion.n_params :],
    )


def test_transform():
    composed = pycvcam.TransformComposition([extrinsic, distortion, intrinsic])
    points = numpy.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    transformed_points = composed.transform(points).transformed_points
    assert transformed_points.shape == (2, 2)  # Should be 2D points
    propagated_points = extrinsic.transform(points).transformed_points
    propagated_points = distortion.transform(propagated_points).transformed_points
    propagated_points = intrinsic.transform(propagated_points).transformed_points
    numpy.testing.assert_allclose(
        transformed_points, propagated_points, rtol=1e-5, atol=1e-8
    )


def test_jacobian():
    composed = pycvcam.TransformComposition([extrinsic, distortion, intrinsic])
    points = numpy.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    result = composed.transform(points, dx=True, dp=True)
    assert result.jacobian_dx.shape == (2, 2, 3)  # ∂output/∂input
    assert result.jacobian_dp.shape == (2, 2, composed.n_params)  # ∂output/∂params


def test_from_to_json(tmp_path):
    composed = pycvcam.TransformComposition([extrinsic, distortion, intrinsic])
    json_path = tmp_path / "composed_transform.json"
    composed.to_json(json_path)
    loaded_composed = pycvcam.TransformComposition.from_json(json_path)
    assert isinstance(loaded_composed, pycvcam.TransformComposition)
    assert loaded_composed.input_dim == composed.input_dim
    assert loaded_composed.output_dim == composed.output_dim
    assert loaded_composed.n_params == composed.n_params
    numpy.testing.assert_array_equal(loaded_composed.parameters, composed.parameters)
