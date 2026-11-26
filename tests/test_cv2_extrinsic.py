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
import cv2


def test_instantiation_empty():
    cv2_extrinsic = pycvcam.Cv2Extrinsic()
    # Type checks
    assert isinstance(
        cv2_extrinsic, pycvcam.Cv2Extrinsic
    ), "The object should be an instance of Cv2Extrinsic."
    assert isinstance(
        cv2_extrinsic, pycvcam.Extrinsic
    ), "The object should be an instance of Extrinsic."
    assert isinstance(
        cv2_extrinsic, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        cv2_extrinsic.n_params == 6
    ), "The number of parameters should be six for Cv2Extrinsic."
    assert cv2_extrinsic.parameters is None, "The parameters should not be None."
    assert (
        cv2_extrinsic.n_constants == 0
    ), "The number of constants should be zero for Cv2Extrinsic."
    assert isinstance(
        cv2_extrinsic.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        cv2_extrinsic.constants.size == 0
    ), "The constants array should be empty for Cv2Extrinsic."
    assert (
        cv2_extrinsic.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert cv2_extrinsic.constants.ndim == 1, "The constants should be a 1D array."


def test_instantiation_with_parameters():
    rvec = numpy.array([0.1, 0.2, 0.3])
    tvec = numpy.array([0.4, 0.5, 0.6])
    parameters = numpy.concatenate([rvec, tvec])
    cv2_extrinsic = pycvcam.Cv2Extrinsic(parameters=parameters)
    assert isinstance(
        cv2_extrinsic, pycvcam.Cv2Extrinsic
    ), "The object should be an instance of Cv2Extrinsic."
    assert isinstance(
        cv2_extrinsic, pycvcam.Extrinsic
    ), "The object should be an instance of Extrinsic."
    assert isinstance(
        cv2_extrinsic, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        cv2_extrinsic.n_params == 6
    ), "The number of parameters should be six for Cv2Extrinsic."
    assert numpy.array_equal(
        cv2_extrinsic.parameters, parameters
    ), "The parameters should match the input array."
    assert (
        cv2_extrinsic.parameters.dtype == numpy.float64
    ), "The parameters should be of type float64."
    assert (
        cv2_extrinsic.n_constants == 0
    ), "The number of constants should be zero for Cv2Extrinsic."
    assert isinstance(
        cv2_extrinsic.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        cv2_extrinsic.constants.size == 0
    ), "The constants array should be empty for Cv2Extrinsic."
    assert (
        cv2_extrinsic.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert cv2_extrinsic.constants.ndim == 1, "The constants should be a 1D array."


def test_instantiation_after_instantiation():
    cv2_extrinsic = pycvcam.Cv2Extrinsic()
    # Set parameters after instantiation
    rvec = numpy.array([0.1, 0.2, 0.3])
    tvec = numpy.array([0.4, 0.5, 0.6])
    parameters = numpy.concatenate([rvec, tvec])
    cv2_extrinsic.parameters = parameters
    assert isinstance(
        cv2_extrinsic, pycvcam.Cv2Extrinsic
    ), "The object should be an instance of Cv2Extrinsic."
    assert isinstance(
        cv2_extrinsic, pycvcam.Extrinsic
    ), "The object should be an instance of Extrinsic."
    assert isinstance(
        cv2_extrinsic, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        cv2_extrinsic.n_params == 6
    ), "The number of parameters should be six for Cv2Extrinsic."
    assert numpy.array_equal(
        cv2_extrinsic.parameters, parameters
    ), "The parameters should match the input array."
    assert (
        cv2_extrinsic.parameters.dtype == numpy.float64
    ), "The parameters should be of type float64."
    assert (
        cv2_extrinsic.n_constants == 0
    ), "The number of constants should be zero for Cv2Extrinsic."
    assert isinstance(
        cv2_extrinsic.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        cv2_extrinsic.constants.size == 0
    ), "The constants array should be empty for Cv2Extrinsic."
    assert (
        cv2_extrinsic.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert cv2_extrinsic.constants.ndim == 1, "The constants should be a 1D array."


def test_various_instantiations():
    rvec = numpy.array([0.1, 0.2, 0.3])
    tvec = numpy.array([0.4, 0.5, 0.6])
    parameters = numpy.concatenate([rvec, tvec])
    # Instantiation with parameters
    cv2_extrinsic = pycvcam.Cv2Extrinsic(parameters=parameters)
    assert numpy.array_equal(
        cv2_extrinsic.parameters, parameters
    ), "The parameters should match the input array."
    cv2_extrinsic = pycvcam.Cv2Extrinsic()
    assert (
        cv2_extrinsic.parameters is None
    ), "The parameters should be None for default instantiation."
    # Instantiation with extrinsic vectors
    cv2_extrinsic = pycvcam.Cv2Extrinsic.from_rt(rvec, tvec)
    assert numpy.array_equal(
        cv2_extrinsic.parameters, parameters
    ), "The parameters should match the input array."
    cv2_extrinsic = pycvcam.Cv2Extrinsic.from_rt(None, None)
    assert (
        cv2_extrinsic.parameters is None
    ), "The parameters should be None for from_vector with None."
    # Instantiation with extrinsic tmatrix
    R = cv2.Rodrigues(rvec)[0]
    RT = numpy.hstack((R, tvec.reshape(3, 1)))
    RT = numpy.vstack((RT, [0, 0, 0, 1]))
    cv2_extrinsic = pycvcam.Cv2Extrinsic.from_tmatrix(RT)
    assert numpy.allclose(
        cv2_extrinsic.parameters, parameters
    ), "The parameters should match the input array."


def test_transform():
    rvec = numpy.array([0.1, 0.2, 0.3])
    tvec = numpy.array([0.4, 0.5, 0.6])
    parameters = numpy.concatenate([rvec, tvec])
    cv2_extrinsic = pycvcam.Cv2Extrinsic(parameters=parameters)
    points = numpy.random.rand(10, 3)  # Random 3D points
    result = cv2_extrinsic.transform(points)
    assert isinstance(
        result, pycvcam.TransformResult
    ), "The result should be an instance of TransformResult."
    assert result.transformed_points.shape == (
        points.shape[0],
        2,
    ), "The shape of the transformed points should match the input points."


def test_save_json_with_parameters(tmp_path):
    rvec = numpy.array([0.1, 0.2, 0.3])
    tvec = numpy.array([0.4, 0.5, 0.6])
    parameters = numpy.concatenate([rvec, tvec])
    cv2_extrinsic = pycvcam.Cv2Extrinsic(parameters=parameters)
    file_path = tmp_path / "cv2_extrinsic.json"
    cv2_extrinsic.to_json(file_path)
    loaded_cv2_extrinsic = pycvcam.Cv2Extrinsic.from_json(file_path)
    assert isinstance(
        loaded_cv2_extrinsic, pycvcam.Cv2Extrinsic
    ), "The loaded object should be an instance of Cv2Extrinsic."
    assert numpy.array_equal(
        loaded_cv2_extrinsic.parameters, cv2_extrinsic.parameters
    ), "The parameters of the loaded object should match the original object."
    assert numpy.array_equal(
        loaded_cv2_extrinsic.constants, cv2_extrinsic.constants
    ), "The constants of the loaded object should match the original object."


def test_copy_with_parameters():
    rvec = numpy.array([0.1, 0.2, 0.3])
    tvec = numpy.array([0.4, 0.5, 0.6])
    parameters = numpy.concatenate([rvec, tvec])
    cv2_extrinsic = pycvcam.Cv2Extrinsic(parameters=parameters)
    cv2_extrinsic_copy = cv2_extrinsic.copy()
    assert isinstance(
        cv2_extrinsic_copy, pycvcam.Cv2Extrinsic
    ), "The copied object should be an instance of Cv2Extrinsic."
    assert numpy.array_equal(
        cv2_extrinsic_copy.parameters, cv2_extrinsic.parameters
    ), "The parameters of the copied object should match the original object."
    assert numpy.array_equal(
        cv2_extrinsic_copy.constants, cv2_extrinsic.constants
    ), "The constants of the copied object should match the original object."


def test_copy_without_parameters():
    cv2_extrinsic = pycvcam.Cv2Extrinsic()
    cv2_extrinsic_copy = cv2_extrinsic.copy()
    assert isinstance(
        cv2_extrinsic_copy, pycvcam.Cv2Extrinsic
    ), "The copied object should be an instance of Cv2Extrinsic."
    assert (
        cv2_extrinsic_copy.parameters is None
    ), "The parameters of the copied object should be None."
    assert numpy.array_equal(
        cv2_extrinsic_copy.constants, cv2_extrinsic.constants
    ), "The constants of the copied object should match the original object."


def test_jacobian_analytic_numeric_match():
    rvec = numpy.array([0.1, 0.2, 0.3])
    tvec = numpy.array([0.4, 0.5, 0.6])
    parameters = numpy.concatenate([rvec, tvec])
    object = pycvcam.Cv2Extrinsic(parameters=parameters)
    points = numpy.random.rand(10, 3)  # Random 3D points
    result_analytic = object.transform(points, dx=True, dp=True)
    epsilon = 1e-8

    # --- dx (∂output/∂input) ---
    assert result_analytic.jacobian_dx is not None
    assert result_analytic.jacobian_dx.shape == (points.shape[0], 2, 3)
    dx_labels = ["X", "Y", "Z"]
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
    assert result_analytic.jacobian_dp.shape == (points.shape[0], 2, 6)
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
