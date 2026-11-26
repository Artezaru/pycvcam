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
import pycvcam
import numpy

from pycvcam.distortion_objects import cv2_distortion


def test_instantiation():
    no_distortion = pycvcam.NoDistortion()
    # Type checks
    assert isinstance(
        no_distortion, pycvcam.NoDistortion
    ), "The object should be an instance of NoDistortion."
    assert isinstance(
        no_distortion, pycvcam.Distortion
    ), "The object should be an instance of Distortion."
    assert isinstance(
        no_distortion, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        no_distortion.n_params == 0
    ), "The number of parameters should be zero for NoDistortion."
    assert isinstance(
        no_distortion.parameters, numpy.ndarray
    ), "The parameters should be a numpy array."
    assert (
        no_distortion.parameters.size == 0
    ), "The parameters array should be empty for NoDistortion."
    assert (
        no_distortion.parameters.dtype == numpy.float64
    ), "The parameters should be of type float64."
    assert no_distortion.parameters.ndim == 1, "The parameters should be a 1D array."
    assert (
        no_distortion.n_constants == 0
    ), "The number of constants should be zero for NoDistortion."
    assert isinstance(
        no_distortion.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        no_distortion.constants.size == 0
    ), "The constants array should be empty for NoDistortion."
    assert (
        no_distortion.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert no_distortion.constants.ndim == 1, "The constants should be a 1D array."


def test_transform():
    no_distortion = pycvcam.NoDistortion()
    points = numpy.random.rand(10, 2)  # Random 2D points
    result = no_distortion.transform(points)
    assert isinstance(
        result, pycvcam.TransformResult
    ), "The result should be an instance of TransformResult."
    assert (
        result.transformed_points.shape == points.shape
    ), "The shape of the transformed points should match the input points."
    assert numpy.allclose(
        result.transformed_points, points
    ), "The transformed points should be the same as the input points for NoDistortion."


def test_inverse_transform():
    no_distortion = pycvcam.NoDistortion()
    points = numpy.random.rand(10, 2)  # Random 2D points
    result = no_distortion.transform(points)
    inverse_result = no_distortion.inverse_transform(result.transformed_points)
    assert isinstance(
        inverse_result, pycvcam.TransformResult
    ), "The inverse result should be an instance of TransformResult."
    assert (
        inverse_result.transformed_points.shape == points.shape
    ), "The shape of the inverse transformed points should match the input points."
    assert numpy.allclose(
        inverse_result.transformed_points, points
    ), "The inverse transformed points should match the original input points."


def test_save_json(tmp_path):
    no_distortion = pycvcam.NoDistortion()
    file_path = tmp_path / "no_distortion.json"
    no_distortion.to_json(file_path)
    loaded_no_distortion = pycvcam.NoDistortion.from_json(file_path)
    assert isinstance(
        loaded_no_distortion, pycvcam.NoDistortion
    ), "The loaded object should be an instance of NoDistortion."
    assert numpy.array_equal(
        loaded_no_distortion.parameters, no_distortion.parameters
    ), "The parameters of the loaded object should match the original object."
    assert numpy.array_equal(
        loaded_no_distortion.constants, no_distortion.constants
    ), "The constants of the loaded object should match the original object."


def test_copy():
    no_distortion = pycvcam.NoDistortion()
    no_distortion_copy = no_distortion.copy()
    assert isinstance(
        no_distortion_copy, pycvcam.NoDistortion
    ), "The copied object should be an instance of NoDistortion."
    assert numpy.array_equal(
        no_distortion_copy.parameters, no_distortion.parameters
    ), "The parameters of the copied object should match the original object."
    assert numpy.array_equal(
        no_distortion_copy.constants, no_distortion.constants
    ), "The constants of the copied object should match the original object."


def test_jacobian_analytic_numeric_match():
    object = pycvcam.NoDistortion()
    points = numpy.random.rand(10, 2)  # Random 2D points
    result_analytic = object.transform(points, dx=True, dp=True)
    epsilon = 1e-8

    # --- dx (∂output/∂input) ---
    assert result_analytic.jacobian_dx is not None
    assert result_analytic.jacobian_dx.shape == (points.shape[0], 2, 2)
    dx_labels = ["X", "Y"]
    for i in range(len(dx_labels)):
        points_plus = points.copy()
        points_plus[:, i] += epsilon
        result_plus = object.transform(points_plus, dx=False, dp=False)
        jacobian_numeric = (
            result_plus.transformed_points - result_analytic.transformed_points
        ) / epsilon
        try:
            numpy.testing.assert_allclose(
                result_analytic.jacobian_dx[..., i],
                jacobian_numeric,
                rtol=1e-3,
                atol=1e-5,
            )
        except AssertionError as e:
            print(
                f"Jacobian mismatch with respect to input coordinate '{dx_labels[i]}'"
            )
            raise e

    # --- dp (∂output/∂parameters) ---
    dp_labels = []
    assert result_analytic.jacobian_dp is not None
    assert result_analytic.jacobian_dp.shape == (points.shape[0], 2, 0)
    param_vec = object.parameters
    for i in range(len(dp_labels)):
        param_plus = param_vec.copy()
        param_plus[i] += epsilon
        object_plus = object.copy()
        object_plus.parameters = param_plus
        result_plus = object_plus.transform(points, dx=False, dp=False)
        jacobian_numeric = (
            result_plus.transformed_points - result_analytic.transformed_points
        ) / epsilon
        try:
            numpy.testing.assert_allclose(
                result_analytic.jacobian_dp[..., i],
                jacobian_numeric,
                rtol=1e-3,
                atol=1e-5,
            )
        except AssertionError as e:
            print(f"Jacobian mismatch with respect to parameter '{dp_labels[i]}'")
            raise e
