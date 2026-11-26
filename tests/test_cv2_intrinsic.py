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
    cv2_intrinsic = pycvcam.Cv2Intrinsic()
    # Type checks
    assert isinstance(
        cv2_intrinsic, pycvcam.Cv2Intrinsic
    ), "The object should be an instance of Cv2Intrinsic."
    assert isinstance(
        cv2_intrinsic, pycvcam.Intrinsic
    ), "The object should be an instance of Intrinsic."
    assert isinstance(
        cv2_intrinsic, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        cv2_intrinsic.n_params == 4
    ), "The number of parameters should be four for Cv2Intrinsic."
    assert cv2_intrinsic.parameters is None, "The parameters should not be None."
    assert (
        cv2_intrinsic.n_constants == 0
    ), "The number of constants should be zero for Cv2Intrinsic."
    assert isinstance(
        cv2_intrinsic.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        cv2_intrinsic.constants.size == 0
    ), "The constants array should be empty for Cv2Intrinsic."
    assert (
        cv2_intrinsic.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert cv2_intrinsic.constants.ndim == 1, "The constants should be a 1D array."


def test_instantiation_with_parameters():
    fx, fy, cx, cy = 800.0, 800.0, 640.0, 480.0
    cv2_intrinsic = pycvcam.Cv2Intrinsic(parameters=numpy.array([fx, fy, cx, cy]))
    assert isinstance(
        cv2_intrinsic, pycvcam.Cv2Intrinsic
    ), "The object should be an instance of Cv2Intrinsic."
    assert isinstance(
        cv2_intrinsic, pycvcam.Intrinsic
    ), "The object should be an instance of Intrinsic."
    assert isinstance(
        cv2_intrinsic, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        cv2_intrinsic.n_params == 4
    ), "The number of parameters should be four for Cv2Intrinsic."
    assert numpy.array_equal(
        cv2_intrinsic.parameters, numpy.array([fx, fy, cx, cy])
    ), "The parameters should match the input array."
    assert (
        cv2_intrinsic.parameters.dtype == numpy.float64
    ), "The parameters should be of type float64."
    assert (
        cv2_intrinsic.n_constants == 0
    ), "The number of constants should be zero for Cv2Intrinsic."
    assert isinstance(
        cv2_intrinsic.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        cv2_intrinsic.constants.size == 0
    ), "The constants array should be empty for Cv2Intrinsic."
    assert (
        cv2_intrinsic.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert cv2_intrinsic.constants.ndim == 1, "The constants should be a 1D array."


def test_instantiation_after_instantiation():
    cv2_intrinsic = pycvcam.Cv2Intrinsic()
    # Set parameters after instantiation
    fx, fy, cx, cy = 800.0, 800.0, 640.0, 480.0
    cv2_intrinsic.parameters = numpy.array([fx, fy, cx, cy])
    assert isinstance(
        cv2_intrinsic, pycvcam.Cv2Intrinsic
    ), "The object should be an instance of Cv2Intrinsic."
    assert isinstance(
        cv2_intrinsic, pycvcam.Intrinsic
    ), "The object should be an instance of Intrinsic."
    assert isinstance(
        cv2_intrinsic, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        cv2_intrinsic.n_params == 4
    ), "The number of parameters should be four for Cv2Intrinsic."
    assert numpy.array_equal(
        cv2_intrinsic.parameters, numpy.array([fx, fy, cx, cy])
    ), "The parameters should match the input array."
    assert (
        cv2_intrinsic.parameters.dtype == numpy.float64
    ), "The parameters should be of type float64."
    assert (
        cv2_intrinsic.n_constants == 0
    ), "The number of constants should be zero for Cv2Intrinsic."
    assert isinstance(
        cv2_intrinsic.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        cv2_intrinsic.constants.size == 0
    ), "The constants array should be empty for Cv2Intrinsic."
    assert (
        cv2_intrinsic.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert cv2_intrinsic.constants.ndim == 1, "The constants should be a 1D array."


def test_various_instantiations():
    fx, fy, cx, cy = 800.0, 800.0, 640.0, 480.0
    # Instantiation with parameters
    cv2_intrinsic = pycvcam.Cv2Intrinsic(parameters=numpy.array([fx, fy, cx, cy]))
    assert numpy.array_equal(
        cv2_intrinsic.parameters, numpy.array([fx, fy, cx, cy])
    ), "The parameters should match the input array."
    cv2_intrinsic = pycvcam.Cv2Intrinsic()
    assert (
        cv2_intrinsic.parameters is None
    ), "The parameters should be None for default instantiation."
    # Instantiation with intrinsic vector
    cv2_intrinsic = pycvcam.Cv2Intrinsic.from_vector(numpy.array([fx, fy, cx, cy]))
    assert numpy.array_equal(
        cv2_intrinsic.parameters, numpy.array([fx, fy, cx, cy])
    ), "The parameters should match the input array."
    cv2_intrinsic = pycvcam.Cv2Intrinsic.from_vector(None)
    assert (
        cv2_intrinsic.parameters is None
    ), "The parameters should be None for from_vector with None."
    # Instantiation with intrinsic matrix
    intrinsic_matrix = numpy.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    cv2_intrinsic = pycvcam.Cv2Intrinsic.from_matrix(intrinsic_matrix)
    assert numpy.array_equal(
        cv2_intrinsic.parameters, numpy.array([fx, fy, cx, cy])
    ), "The parameters should match the input array."
    cv2_intrinsic = pycvcam.Cv2Intrinsic.from_matrix(None)
    assert (
        cv2_intrinsic.parameters is None
    ), "The parameters should be None for from_matrix with None."


def test_transform():
    fx, fy, cx, cy = 800.0, 800.0, 640.0, 480.0
    cv2_intrinsic = pycvcam.Cv2Intrinsic(parameters=numpy.array([fx, fy, cx, cy]))
    points = numpy.random.rand(10, 2)  # Random 2D points
    result = cv2_intrinsic.transform(points)
    assert isinstance(
        result, pycvcam.TransformResult
    ), "The result should be an instance of TransformResult."
    assert (
        result.transformed_points.shape == points.shape
    ), "The shape of the transformed points should match the input points."


def test_transform_inverse():
    fx, fy, cx, cy = 800.0, 800.0, 640.0, 480.0
    cv2_intrinsic = pycvcam.Cv2Intrinsic(parameters=numpy.array([fx, fy, cx, cy]))
    points = numpy.random.rand(10, 2)  # Random 2D points
    result = cv2_intrinsic.transform(points)
    inverse_result = cv2_intrinsic.inverse_transform(result.transformed_points)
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
    fx, fy, cx, cy = 800.0, 800.0, 640.0, 480.0
    cv2_intrinsic = pycvcam.Cv2Intrinsic(parameters=numpy.array([fx, fy, cx, cy]))
    file_path = tmp_path / "cv2_intrinsic.json"
    cv2_intrinsic.to_json(file_path)
    loaded_cv2_intrinsic = pycvcam.Cv2Intrinsic.from_json(file_path)
    assert isinstance(
        loaded_cv2_intrinsic, pycvcam.Cv2Intrinsic
    ), "The loaded object should be an instance of Cv2Intrinsic."
    assert numpy.array_equal(
        loaded_cv2_intrinsic.parameters, cv2_intrinsic.parameters
    ), "The parameters of the loaded object should match the original object."
    assert numpy.array_equal(
        loaded_cv2_intrinsic.constants, cv2_intrinsic.constants
    ), "The constants of the loaded object should match the original object."


def test_copy_with_parameters():
    fx, fy, cx, cy = 800.0, 800.0, 640.0, 480.0
    cv2_intrinsic = pycvcam.Cv2Intrinsic(parameters=numpy.array([fx, fy, cx, cy]))
    cv2_intrinsic_copy = cv2_intrinsic.copy()
    assert isinstance(
        cv2_intrinsic_copy, pycvcam.Cv2Intrinsic
    ), "The copied object should be an instance of Cv2Intrinsic."
    assert numpy.array_equal(
        cv2_intrinsic_copy.parameters, cv2_intrinsic.parameters
    ), "The parameters of the copied object should match the original object."
    assert numpy.array_equal(
        cv2_intrinsic_copy.constants, cv2_intrinsic.constants
    ), "The constants of the copied object should match the original object."


def test_copy_without_parameters():
    cv2_intrinsic = pycvcam.Cv2Intrinsic()
    cv2_intrinsic_copy = cv2_intrinsic.copy()
    assert isinstance(
        cv2_intrinsic_copy, pycvcam.Cv2Intrinsic
    ), "The copied object should be an instance of Cv2Intrinsic."
    assert (
        cv2_intrinsic_copy.parameters is None
    ), "The parameters of the copied object should be None."
    assert numpy.array_equal(
        cv2_intrinsic_copy.constants, cv2_intrinsic.constants
    ), "The constants of the copied object should match the original object."


def test_jacobian_analytic_numeric_match():
    fx, fy, cx, cy = 800.0, 800.0, 640.0, 480.0
    object = pycvcam.Cv2Intrinsic(parameters=numpy.array([fx, fy, cx, cy]))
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
    dp_labels = object.parameter_names
    assert result_analytic.jacobian_dp is not None
    assert result_analytic.jacobian_dp.shape == (points.shape[0], 2, 4)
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
