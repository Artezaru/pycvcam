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
import pyzernike


def test_instantiation_empty():
    zernike_distortion = pycvcam.ZernikeDistortion()
    # Type checks
    assert isinstance(
        zernike_distortion, pycvcam.ZernikeDistortion
    ), "The object should be an instance of ZernikeDistortion."
    assert isinstance(
        zernike_distortion, pycvcam.Distortion
    ), "The object should be an instance of Distortion."
    assert isinstance(
        zernike_distortion, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        zernike_distortion.n_params == 0
    ), "The number of parameters should be zero for ZernikeDistortion."
    assert isinstance(
        zernike_distortion.parameters, numpy.ndarray
    ), "The parameters should be a numpy array."
    assert (
        zernike_distortion.parameters.size == 0
    ), "The parameters array should be empty for ZernikeDistortion."
    assert (
        zernike_distortion.parameters.dtype == numpy.float64
    ), "The parameters should be of type float64."
    assert (
        zernike_distortion.parameters.ndim == 1
    ), "The parameters should be a 1D array."
    assert (
        zernike_distortion.n_constants == 4
    ), "The number of constants should be four for ZernikeDistortion."
    assert isinstance(
        zernike_distortion.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        zernike_distortion.constants.size == 4
    ), "The constants array should have four elements for ZernikeDistortion."
    assert (
        zernike_distortion.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert zernike_distortion.constants.ndim == 1, "The constants should be a 1D array."


@pytest.mark.parametrize("n_params", [0, 2, 6, 12, 20, 30])
def test_instantiation_with_parameters(n_params):
    parameters = numpy.random.rand(n_params)
    zernike_distortion = pycvcam.ZernikeDistortion(parameters=parameters)
    assert isinstance(
        zernike_distortion, pycvcam.ZernikeDistortion
    ), "The object should be an instance of ZernikeDistortion."
    assert isinstance(
        zernike_distortion, pycvcam.Distortion
    ), "The object should be an instance of Distortion."
    assert isinstance(
        zernike_distortion, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        zernike_distortion.n_params == n_params
    ), f"The number of parameters should be {n_params} for ZernikeDistortion."
    assert numpy.array_equal(
        zernike_distortion.parameters, parameters
    ), "The parameters should match the input array."
    assert (
        zernike_distortion.parameters.dtype == numpy.float64
    ), "The parameters should be of type float64."
    assert (
        zernike_distortion.n_constants == 4
    ), "The number of constants should be four for ZernikeDistortion."
    assert isinstance(
        zernike_distortion.constants, numpy.ndarray
    ), "The constants should be a numpy array."
    assert (
        zernike_distortion.constants.size == 4
    ), "The constants array should have four elements for ZernikeDistortion."
    assert (
        zernike_distortion.constants.dtype == numpy.float64
    ), "The constants should be of type float64."
    assert zernike_distortion.constants.ndim == 1, "The constants should be a 1D array."


@pytest.mark.parametrize("n_params", [1, 7, 10, 13])
def test_instantiation_with_invalid_parameters(n_params):
    parameters = numpy.random.rand(n_params)
    with pytest.raises(ValueError):
        pycvcam.ZernikeDistortion(parameters=parameters)


@pytest.mark.parametrize("n_params", [0, 2, 6, 12, 20, 30])
def test_instantiation_with_n_params(n_params):
    zernike_distortion = pycvcam.ZernikeDistortion(n_params=n_params)
    assert isinstance(
        zernike_distortion, pycvcam.ZernikeDistortion
    ), "The object should be an instance of ZernikeDistortion."
    assert isinstance(
        zernike_distortion, pycvcam.Distortion
    ), "The object should be an instance of Distortion."
    assert isinstance(
        zernike_distortion, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        zernike_distortion.n_params == n_params
    ), f"The number of parameters should be {n_params} for ZernikeDistortion."
    if n_params > 0:
        assert (
            zernike_distortion.parameters is None
        ), "The parameters should be None when instantiated with n_params."
    else:
        assert (
            zernike_distortion.parameters is not None
        ), "The parameters should not be None when instantiated with n_params=0."
        assert (
            zernike_distortion.parameters.size == 0
        ), "The parameters array should be empty for ZernikeDistortion with n_params=0."
        assert (
            zernike_distortion.parameters.dtype == numpy.float64
        ), "The parameters should be of type float64."
        assert (
            zernike_distortion.parameters.ndim == 1
        ), "The parameters should be a 1D array."


@pytest.mark.parametrize("n_params", [0, 2, 6, 12, 20, 30])
def test_instantiation_after_instantiation(n_params):
    zernike_distortion = pycvcam.ZernikeDistortion(n_params=n_params)
    # Set parameters after instantiation
    parameters = numpy.random.rand(n_params)
    zernike_distortion.parameters = parameters
    assert isinstance(
        zernike_distortion, pycvcam.ZernikeDistortion
    ), "The object should be an instance of ZernikeDistortion."
    assert isinstance(
        zernike_distortion, pycvcam.Distortion
    ), "The object should be an instance of Distortion."
    assert isinstance(
        zernike_distortion, pycvcam.Transform
    ), "The object should be an instance of Transform."
    # Property checks
    assert (
        zernike_distortion.n_params == n_params
    ), f"The number of parameters should be {n_params} for ZernikeDistortion."
    assert numpy.array_equal(
        zernike_distortion.parameters, parameters
    ), "The parameters should match the input array."
    assert (
        zernike_distortion.parameters.dtype == numpy.float64
    ), "The parameters should be of type float64."


@pytest.mark.parametrize("n_params", [0, 2, 6, 12, 20, 30])
def test_transform(n_params):
    parameters = numpy.random.rand(n_params)
    zernike_distortion = pycvcam.ZernikeDistortion(parameters=parameters)
    zernike_distortion.radius = numpy.sqrt(2) * 1.1
    points = numpy.random.rand(10, 2)  # Random 2D points
    result = zernike_distortion.transform(points)
    assert isinstance(
        result, pycvcam.TransformResult
    ), "The result should be an instance of TransformResult."
    assert (
        result.transformed_points.shape == points.shape
    ), "The shape of the transformed points should match the input points."


@pytest.mark.parametrize("n_params", [0, 2, 6, 12, 20, 30])
def test_inverse_transform(n_params):
    parameters = numpy.random.rand(n_params) / 1000
    zernike_distortion = pycvcam.ZernikeDistortion(parameters=parameters)
    points = numpy.random.rand(10, 2)  # Random 2D points
    points = 0.1 * 0.9 * points  # Scale points to be within the radius
    zernike_distortion.radius = numpy.max(numpy.linalg.norm(points, axis=1)) * 1.1
    result = zernike_distortion.transform(points)
    inverse_result = zernike_distortion.inverse_transform(result.transformed_points)
    assert isinstance(
        inverse_result, pycvcam.TransformResult
    ), "The inverse result should be an instance of TransformResult."
    assert (
        inverse_result.transformed_points.shape == points.shape
    ), "The shape of the inverse transformed points should match the input points."
    assert numpy.allclose(
        inverse_result.transformed_points, points
    ), "The inverse transformed points should match the original input points."


@pytest.mark.parametrize("n_params", [0, 2, 6, 12, 20, 30])
def test_save_json_with_parameters(tmp_path, n_params):
    parameters = numpy.random.rand(n_params)
    zernike_distortion = pycvcam.ZernikeDistortion(parameters=parameters)
    file_path = tmp_path / "zernike_distortion.json"
    zernike_distortion.to_json(file_path)
    loaded_zernike_distortion = pycvcam.ZernikeDistortion.from_json(file_path)
    assert isinstance(
        loaded_zernike_distortion, pycvcam.ZernikeDistortion
    ), "The loaded object should be an instance of ZernikeDistortion."
    assert numpy.array_equal(
        loaded_zernike_distortion.parameters, zernike_distortion.parameters
    ), "The parameters of the loaded object should match the original object."
    assert numpy.array_equal(
        loaded_zernike_distortion.constants, zernike_distortion.constants
    ), "The constants of the loaded object should match the original object."


@pytest.mark.parametrize("n_params", [0, 2, 6, 12, 20, 30])
def test_copy_with_parameters(n_params):
    parameters = numpy.random.rand(n_params)
    zernike_distortion = pycvcam.ZernikeDistortion(parameters=parameters)
    zernike_distortion_copy = zernike_distortion.copy()
    assert isinstance(
        zernike_distortion_copy, pycvcam.ZernikeDistortion
    ), "The copied object should be an instance of ZernikeDistortion."
    assert numpy.array_equal(
        zernike_distortion_copy.parameters, zernike_distortion.parameters
    ), "The parameters of the copied object should match the original object."
    assert numpy.array_equal(
        zernike_distortion_copy.constants, zernike_distortion.constants
    ), "The constants of the copied object should match the original object."


@pytest.mark.parametrize("n_params", [0, 2, 6, 12, 20, 30])
def test_copy_without_parameters(n_params):
    zernike_distortion = pycvcam.ZernikeDistortion(n_params=n_params)
    zernike_distortion_copy = zernike_distortion.copy()
    assert isinstance(
        zernike_distortion_copy, pycvcam.ZernikeDistortion
    ), "The copied object should be an instance of ZernikeDistortion."
    if n_params > 0:
        assert (
            zernike_distortion_copy.parameters is None
        ), "The parameters of the copied object should be None when n_params > 0."


@pytest.mark.parametrize(
    ("n", "m"), [(0, 0), (1, 0), (1, 1), (2, 0), (2, 2), (3, 1), (3, 3)]
)
def test_jacobian_analytic_numeric_match_single_term_polar(n, m):
    rho = numpy.random.rand() * 0.9  # Random radius between 0 and 0.9
    theta = numpy.random.rand() * 2 * numpy.pi  # Random angle between 0 and 2π
    result = pyzernike.zernike_polynomial(
        n=[n, n, n],
        m=[m, m, m],
        rho=rho,
        theta=theta,
        rho_derivative=[0, 1, 0],
        theta_derivative=[0, 0, 1],
    )
    Z, Z_dr, Z_dt = result
    epsilon = 1e-8

    # Numerical derivatives
    rho_plus = rho + epsilon
    Z_plus = pyzernike.zernike_polynomial(
        n=[n],
        m=[m],
        rho=rho_plus,
        theta=theta,
        rho_derivative=[0],
        theta_derivative=[0],
    )[0]
    jacobian_numeric_rho = (Z_plus - Z) / epsilon
    numpy.testing.assert_allclose(Z_dr, jacobian_numeric_rho, rtol=1e-3, atol=1e-5)
    theta_plus = theta + epsilon
    Z_plus = pyzernike.zernike_polynomial(
        n=[n],
        m=[m],
        rho=rho,
        theta=theta_plus,
        rho_derivative=[0],
        theta_derivative=[0],
    )[0]
    jacobian_numeric_theta = (Z_plus - Z) / epsilon
    numpy.testing.assert_allclose(Z_dt, jacobian_numeric_theta, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize(
    ("n", "m"), [(0, 0), (1, 0), (1, 1), (2, 0), (2, 2), (3, 1), (3, 3)]
)
def test_jacobian_analytic_numeric_match_single_term_cart(n, m):
    rho = numpy.random.rand() * 0.9  # Random radius between 0 and 0.9
    theta = numpy.random.rand() * 2 * numpy.pi  # Random angle between 0 and 2π
    x = rho * numpy.cos(theta)
    y = rho * numpy.sin(theta)
    result = pyzernike.xy_zernike_polynomial(
        n=[n, n, n],
        m=[m, m, m],
        x=x,
        y=y,
        x_derivative=[0, 1, 0],
        y_derivative=[0, 0, 1],
    )
    Z, Z_dx, Z_dy = result
    epsilon = 1e-8

    # Numerical derivatives
    x_plus = x + epsilon
    Z_plus = pyzernike.xy_zernike_polynomial(
        n=[n],
        m=[m],
        x=x_plus,
        y=y,
        x_derivative=[0],
        y_derivative=[0],
    )[0]
    jacobian_numeric_dx = (Z_plus - Z) / epsilon
    numpy.testing.assert_allclose(Z_dx, jacobian_numeric_dx, rtol=1e-3, atol=1e-5)
    y_plus = y + epsilon
    Z_plus = pyzernike.xy_zernike_polynomial(
        n=[n],
        m=[m],
        x=x,
        y=y_plus,
        x_derivative=[0],
        y_derivative=[0],
    )[0]
    jacobian_numeric_dy = (Z_plus - Z) / epsilon
    numpy.testing.assert_allclose(Z_dy, jacobian_numeric_dy, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("n_params", [0, 2, 6, 12, 20, 30])
def test_jacobian_analytic_numeric_match(n_params):
    parameters = numpy.random.rand(n_params) / 100
    object = pycvcam.ZernikeDistortion(parameters=parameters)
    points = 0.1 + 0.8 * numpy.random.rand(10, 2)  # Random 2D points
    epsilon = 1e-8

    object.radius = numpy.sqrt(2) * 1.1
    result_analytic = object.transform(points, dx=True, dp=True)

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
    print("NEXT CALL FOR dp", n_params)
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
