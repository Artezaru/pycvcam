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


def test_instantiation_empty():
    skew_intrinsic = pycvcam.SkewIntrinsic()
    # Type checks
    assert isinstance(
        skew_intrinsic, pycvcam.SkewIntrinsic
    ), "The object should be an instance of SkewIntrinsic."
    assert isinstance(
        skew_intrinsic, pycvcam.Intrinsic
    ), "The object should be an instance of Intrinsic."
    assert isinstance(
        skew_intrinsic, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        skew_intrinsic.n_params == 5
    ), "The number of parameters should be five for SkewIntrinsic."
    assert skew_intrinsic.parameters is None, "The parameters should not be None."
    assert (
        skew_intrinsic.n_constants == 0
    ), "The number of constants should be zero for SkewIntrinsic."
    assert isinstance(
        skew_intrinsic.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        skew_intrinsic.constants.size == 0
    ), "The constants array should be empty for SkewIntrinsic."
    assert (
        skew_intrinsic.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert skew_intrinsic.constants.ndim == 1, "The constants should be a 1D array."


def test_instantiation_with_parameters():
    fx, fy, cx, cy, s = 800.0, 800.0, 640.0, 480.0, 2.1
    skew_intrinsic = pycvcam.SkewIntrinsic(parameters=numpy.array([fx, fy, cx, cy, s]))
    assert isinstance(
        skew_intrinsic, pycvcam.SkewIntrinsic
    ), "The object should be an instance of SkewIntrinsic."
    assert isinstance(
        skew_intrinsic, pycvcam.Intrinsic
    ), "The object should be an instance of Intrinsic."
    assert isinstance(
        skew_intrinsic, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        skew_intrinsic.n_params == 5
    ), "The number of parameters should be five for SkewIntrinsic."
    assert numpy.array_equal(
        skew_intrinsic.parameters, numpy.array([fx, fy, cx, cy, s])
    ), "The parameters should match the input array."
    assert (
        skew_intrinsic.parameters.dtype == numpy.float64
    ), "The parameters should be of type float64."
    assert (
        skew_intrinsic.n_constants == 0
    ), "The number of constants should be zero for SkewIntrinsic."
    assert isinstance(
        skew_intrinsic.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        skew_intrinsic.constants.size == 0
    ), "The constants array should be empty for SkewIntrinsic."
    assert (
        skew_intrinsic.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert skew_intrinsic.constants.ndim == 1, "The constants should be a 1D array."


def test_instantiation_after_instantiation():
    skew_intrinsic = pycvcam.SkewIntrinsic()
    # Set parameters after instantiation
    fx, fy, cx, cy, s = 800.0, 800.0, 640.0, 480.0, 2.1
    skew_intrinsic.parameters = numpy.array([fx, fy, cx, cy, s])
    assert isinstance(
        skew_intrinsic, pycvcam.SkewIntrinsic
    ), "The object should be an instance of SkewIntrinsic."
    assert isinstance(
        skew_intrinsic, pycvcam.Intrinsic
    ), "The object should be an instance of Intrinsic."
    assert isinstance(
        skew_intrinsic, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        skew_intrinsic.n_params == 5
    ), "The number of parameters should be five for SkewIntrinsic."
    assert numpy.array_equal(
        skew_intrinsic.parameters, numpy.array([fx, fy, cx, cy, s])
    ), "The parameters should match the input array."
    assert (
        skew_intrinsic.parameters.dtype == numpy.float64
    ), "The parameters should be of type float64."
    assert (
        skew_intrinsic.n_constants == 0
    ), "The number of constants should be zero for SkewIntrinsic."
    assert isinstance(
        skew_intrinsic.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        skew_intrinsic.constants.size == 0
    ), "The constants array should be empty for SkewIntrinsic."
    assert (
        skew_intrinsic.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert skew_intrinsic.constants.ndim == 1, "The constants should be a 1D array."


def test_various_instantiations():
    fx, fy, cx, cy, s = 800.0, 800.0, 640.0, 480.0, 2.1
    # Instantiation with parameters
    skew_intrinsic = pycvcam.SkewIntrinsic(parameters=numpy.array([fx, fy, cx, cy, s]))
    assert numpy.array_equal(
        skew_intrinsic.parameters, numpy.array([fx, fy, cx, cy, s])
    ), "The parameters should match the input array."
    skew_intrinsic = pycvcam.SkewIntrinsic()
    assert (
        skew_intrinsic.parameters is None
    ), "The parameters should be None for default instantiation."
    # Instantiation with intrinsic vector
    skew_intrinsic = pycvcam.SkewIntrinsic.from_vector(numpy.array([fx, fy, cx, cy, s]))
    assert numpy.array_equal(
        skew_intrinsic.parameters, numpy.array([fx, fy, cx, cy, s])
    ), "The parameters should match the input array."
    skew_intrinsic = pycvcam.SkewIntrinsic.from_vector(None)
    assert (
        skew_intrinsic.parameters is None
    ), "The parameters should be None for from_vector with None."
    # Instantiation with intrinsic matrix
    intrinsic_matrix = numpy.array([[fx, s, cx], [0, fy, cy], [0, 0, 1]])
    skew_intrinsic = pycvcam.SkewIntrinsic.from_matrix(intrinsic_matrix)
    assert numpy.array_equal(
        skew_intrinsic.parameters, numpy.array([fx, fy, cx, cy, s])
    ), "The parameters should match the input array."
    skew_intrinsic = pycvcam.SkewIntrinsic.from_matrix(None)
    assert (
        skew_intrinsic.parameters is None
    ), "The parameters should be None for from_matrix with None."


def test_transform():
    fx, fy, cx, cy, s = 800.0, 800.0, 640.0, 480.0, 2.1
    skew_intrinsic = pycvcam.SkewIntrinsic(parameters=numpy.array([fx, fy, cx, cy, s]))
    points = numpy.random.rand(10, 2)  # Random 2D points
    result = skew_intrinsic.transform(points)
    assert isinstance(
        result, pycvcam.TransformResult
    ), "The result should be an instance of TransformResult."
    assert (
        result.transformed_points.shape == points.shape
    ), "The shape of the transformed points should match the input points."


def test_inverse_transform():
    fx, fy, cx, cy, s = 800.0, 800.0, 640.0, 480.0, 2.1
    skew_intrinsic = pycvcam.SkewIntrinsic(parameters=numpy.array([fx, fy, cx, cy, s]))
    points = numpy.random.rand(10, 2)  # Random 2D points
    result = skew_intrinsic.transform(points)
    inverse_result = skew_intrinsic.inverse_transform(result.transformed_points)
    assert isinstance(
        inverse_result, pycvcam.TransformResult
    ), "The inverse result should be an instance of TransformResult."
    assert (
        inverse_result.transformed_points.shape == points.shape
    ), "The shape of the inverse transformed points should match the input points."
    assert numpy.allclose(
        inverse_result.transformed_points, points
    ), "The inverse transformed points should match the original input points."


def test_save_json_with_parameters(tmp_path):
    fx, fy, cx, cy, s = 800.0, 800.0, 640.0, 480.0, 2.1
    skew_intrinsic = pycvcam.SkewIntrinsic(parameters=numpy.array([fx, fy, cx, cy, s]))
    file_path = tmp_path / "skew_intrinsic.json"
    skew_intrinsic.to_json(file_path)
    loaded_skew_intrinsic = pycvcam.SkewIntrinsic.from_json(file_path)
    assert isinstance(
        loaded_skew_intrinsic, pycvcam.SkewIntrinsic
    ), "The loaded object should be an instance of SkewIntrinsic."
    assert numpy.array_equal(
        loaded_skew_intrinsic.parameters, skew_intrinsic.parameters
    ), "The parameters of the loaded object should match the original object."
    assert numpy.array_equal(
        loaded_skew_intrinsic.constants, skew_intrinsic.constants
    ), "The constants of the loaded object should match the original object."


def test_copy_with_parameters():
    fx, fy, cx, cy, s = 800.0, 800.0, 640.0, 480.0, 2.1
    skew_intrinsic = pycvcam.SkewIntrinsic(parameters=numpy.array([fx, fy, cx, cy, s]))
    skew_intrinsic_copy = skew_intrinsic.copy()
    assert isinstance(
        skew_intrinsic_copy, pycvcam.SkewIntrinsic
    ), "The copied object should be an instance of SkewIntrinsic."
    assert numpy.array_equal(
        skew_intrinsic_copy.parameters, skew_intrinsic.parameters
    ), "The parameters of the copied object should match the original object."
    assert numpy.array_equal(
        skew_intrinsic_copy.constants, skew_intrinsic.constants
    ), "The constants of the copied object should match the original object."


def test_copy_without_parameters():
    skew_intrinsic = pycvcam.SkewIntrinsic()
    skew_intrinsic_copy = skew_intrinsic.copy()
    assert isinstance(
        skew_intrinsic_copy, pycvcam.SkewIntrinsic
    ), "The copied object should be an instance of SkewIntrinsic."
    assert (
        skew_intrinsic_copy.parameters is None
    ), "The parameters of the copied object should be None."
    assert numpy.array_equal(
        skew_intrinsic_copy.constants, skew_intrinsic.constants
    ), "The constants of the copied object should match the original object."


def test_jacobian_analytic_numeric_match():
    fx, fy, cx, cy, s = 800.0, 800.0, 640.0, 480.0, 2.1
    object = pycvcam.SkewIntrinsic(parameters=numpy.array([fx, fy, cx, cy, s]))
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
    dp_labels = ["fx", "fy", "cx", "cy", "s"]
    assert result_analytic.jacobian_dp is not None
    assert result_analytic.jacobian_dp.shape == (points.shape[0], 2, 5)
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
