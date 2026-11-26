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
    cv2_distortion = pycvcam.Cv2Distortion()
    # Type checks
    assert isinstance(
        cv2_distortion, pycvcam.Cv2Distortion
    ), "The object should be an instance of Cv2Distortion."
    assert isinstance(
        cv2_distortion, pycvcam.Distortion
    ), "The object should be an instance of Distortion."
    assert isinstance(
        cv2_distortion, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        cv2_distortion.n_params == 0
    ), "The number of parameters should be zero for Cv2Distortion."
    assert isinstance(
        cv2_distortion.parameters, numpy.ndarray
    ), "The parameters should be a numpy array."
    assert (
        cv2_distortion.parameters.size == 0
    ), "The parameters array should be empty for Cv2Distortion."
    assert (
        cv2_distortion.parameters.dtype == numpy.float64
    ), "The parameters should be of type float64."
    assert cv2_distortion.parameters.ndim == 1, "The parameters should be a 1D array."
    assert (
        cv2_distortion.n_constants == 0
    ), "The number of constants should be zero for Cv2Distortion."
    assert isinstance(
        cv2_distortion.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        cv2_distortion.constants.size == 0
    ), "The constants array should be empty for Cv2Distortion."
    assert (
        cv2_distortion.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert cv2_distortion.constants.ndim == 1, "The constants should be a 1D array."


@pytest.mark.parametrize("n_params", [0, 4, 5, 8, 12, 14])
def test_instantiation_with_parameters(n_params):
    parameters = numpy.random.rand(n_params)
    cv2_distortion = pycvcam.Cv2Distortion(parameters=parameters)
    assert isinstance(
        cv2_distortion, pycvcam.Cv2Distortion
    ), "The object should be an instance of Cv2Distortion."
    assert isinstance(
        cv2_distortion, pycvcam.Distortion
    ), "The object should be an instance of Distortion."
    assert isinstance(
        cv2_distortion, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        cv2_distortion.n_params == n_params
    ), f"The number of parameters should be {n_params} for Cv2Distortion."
    assert numpy.array_equal(
        cv2_distortion.parameters, parameters
    ), "The parameters should match the input array."
    assert (
        cv2_distortion.parameters.dtype == numpy.float64
    ), "The parameters should be of type float64."
    assert (
        cv2_distortion.n_constants == 0
    ), "The number of constants should be zero for Cv2Distortion."
    assert isinstance(
        cv2_distortion.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        cv2_distortion.constants.size == 0
    ), "The constants array should be empty for Cv2Distortion."
    assert (
        cv2_distortion.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert cv2_distortion.constants.ndim == 1, "The constants should be a 1D array."


@pytest.mark.parametrize("n_params", [1, 6, 10, 13])
def test_instantiation_with_invalid_parameters(n_params):
    parameters = numpy.random.rand(n_params)
    with pytest.raises(ValueError):
        pycvcam.Cv2Distortion(parameters=parameters)


@pytest.mark.parametrize("n_params", [0, 4, 5, 8, 12, 14])
def test_instantiation_with_n_params(n_params):
    cv2_distortion = pycvcam.Cv2Distortion(n_params=n_params)
    assert isinstance(
        cv2_distortion, pycvcam.Cv2Distortion
    ), "The object should be an instance of Cv2Distortion."
    assert isinstance(
        cv2_distortion, pycvcam.Distortion
    ), "The object should be an instance of Distortion."
    assert isinstance(
        cv2_distortion, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        cv2_distortion.n_params == n_params
    ), f"The number of parameters should be {n_params} for Cv2Distortion."
    if n_params > 0:
        assert (
            cv2_distortion.parameters is None
        ), "The parameters should be None when instantiated with n_params."
    else:
        assert (
            cv2_distortion.parameters is not None
        ), "The parameters should not be None when instantiated with n_params=0."
        assert (
            cv2_distortion.parameters.size == 0
        ), "The parameters array should be empty for Cv2Distortion with n_params=0."
        assert (
            cv2_distortion.parameters.dtype == numpy.float64
        ), "The parameters should be of type float64."
        assert (
            cv2_distortion.parameters.ndim == 1
        ), "The parameters should be a 1D array."
    assert (
        cv2_distortion.n_constants == 0
    ), "The number of constants should be zero for Cv2Distortion."
    assert isinstance(
        cv2_distortion.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        cv2_distortion.constants.size == 0
    ), "The constants array should be empty for Cv2Distortion."
    assert (
        cv2_distortion.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert cv2_distortion.constants.ndim == 1, "The constants should be a 1D array."


@pytest.mark.parametrize("n_params", [0, 4, 5, 8, 12, 14])
def test_instantiation_after_instantiation(n_params):
    cv2_distortion = pycvcam.Cv2Distortion(n_params=n_params)
    # Set parameters after instantiation
    parameters = numpy.random.rand(n_params)
    cv2_distortion.parameters = parameters
    assert isinstance(
        cv2_distortion, pycvcam.Cv2Distortion
    ), "The object should be an instance of Cv2Distortion."
    assert isinstance(
        cv2_distortion, pycvcam.Distortion
    ), "The object should be an instance of Distortion."
    assert isinstance(
        cv2_distortion, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        cv2_distortion.n_params == n_params
    ), f"The number of parameters should be {n_params} for Cv2Distortion."
    assert numpy.array_equal(
        cv2_distortion.parameters, parameters
    ), "The parameters should match the input array."
    assert (
        cv2_distortion.parameters.dtype == numpy.float64
    ), "The parameters should be of type float64."
    assert (
        cv2_distortion.n_constants == 0
    ), "The number of constants should be zero for Cv2Distortion."
    assert isinstance(
        cv2_distortion.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        cv2_distortion.constants.size == 0
    ), "The constants array should be empty for Cv2Distortion."
    assert (
        cv2_distortion.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert cv2_distortion.constants.ndim == 1, "The constants should be a 1D array."


@pytest.mark.parametrize("n_params", [0, 4, 5, 8, 12, 14])
def test_transform(n_params):
    parameters = numpy.random.rand(n_params)
    cv2_distortion = pycvcam.Cv2Distortion(parameters=parameters)
    points = numpy.random.rand(10, 2)  # Random 2D points
    result = cv2_distortion.transform(points)
    assert isinstance(
        result, pycvcam.TransformResult
    ), "The result should be an instance of TransformResult."
    assert (
        result.transformed_points.shape == points.shape
    ), "The shape of the transformed points should match the input points."


@pytest.mark.parametrize("n_params", [0, 4, 5, 8, 12, 14])
def test_inverse_transform(n_params):
    parameters = 1e-3 * numpy.random.rand(n_params)
    cv2_distortion = pycvcam.Cv2Distortion(parameters=parameters)
    points = numpy.random.rand(10, 2)  # Random 2D points
    result = cv2_distortion.transform(points)
    inverse_result = cv2_distortion.inverse_transform(result.transformed_points)
    assert isinstance(
        inverse_result, pycvcam.TransformResult
    ), "The inverse result should be an instance of TransformResult."
    assert (
        inverse_result.transformed_points.shape == points.shape
    ), "The shape of the inverse transformed points should match the input points."
    assert numpy.allclose(
        inverse_result.transformed_points, points
    ), "The inverse transformed points should match the original input points."


@pytest.mark.parametrize("n_params", [0, 4, 5, 8, 12, 14])
def test_save_json_with_parameters(tmp_path, n_params):
    parameters = numpy.random.rand(n_params) / 100
    cv2_distortion = pycvcam.Cv2Distortion(parameters=parameters)
    file_path = tmp_path / "cv2_distortion.json"
    cv2_distortion.to_json(file_path)
    loaded_cv2_distortion = pycvcam.Cv2Distortion.from_json(file_path)
    assert isinstance(
        loaded_cv2_distortion, pycvcam.Cv2Distortion
    ), "The loaded object should be an instance of Cv2Distortion."
    assert numpy.array_equal(
        loaded_cv2_distortion.parameters, cv2_distortion.parameters
    ), "The parameters of the loaded object should match the original object."
    assert numpy.array_equal(
        loaded_cv2_distortion.constants, cv2_distortion.constants
    ), "The constants of the loaded object should match the original object."


@pytest.mark.parametrize("n_params", [0, 4, 5, 8, 12, 14])
def test_copy_with_parameters(n_params):
    parameters = numpy.random.rand(n_params)
    cv2_distortion = pycvcam.Cv2Distortion(parameters=parameters)
    cv2_distortion_copy = cv2_distortion.copy()
    assert isinstance(
        cv2_distortion_copy, pycvcam.Cv2Distortion
    ), "The copied object should be an instance of Cv2Distortion."
    assert numpy.array_equal(
        cv2_distortion_copy.parameters, cv2_distortion.parameters
    ), "The parameters of the copied object should match the original object."
    assert numpy.array_equal(
        cv2_distortion_copy.constants, cv2_distortion.constants
    ), "The constants of the copied object should match the original object."


@pytest.mark.parametrize("n_params", [0, 4, 5, 8, 12, 14])
def test_copy_without_parameters(n_params):
    cv2_distortion = pycvcam.Cv2Distortion(n_params=n_params)
    cv2_distortion_copy = cv2_distortion.copy()
    assert isinstance(
        cv2_distortion_copy, pycvcam.Cv2Distortion
    ), "The copied object should be an instance of Cv2Distortion."
    if n_params > 0:
        assert (
            cv2_distortion_copy.parameters is None
        ), "The parameters of the copied object should be None when n_params > 0."


@pytest.mark.parametrize("n_params", [0, 4, 5, 8, 12, 14])
def test_jacobian_analytic_numeric_match(n_params):
    parameters = numpy.random.rand(n_params)
    object = pycvcam.Cv2Distortion(parameters=parameters)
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
    dp_labels = dp_labels[:n_params]
    assert result_analytic.jacobian_dp is not None
    assert result_analytic.jacobian_dp.shape == (points.shape[0], 2, n_params)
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
