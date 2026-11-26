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

from __future__ import annotations
from typing import Optional, Tuple, Dict, List, Any
from numpy.typing import ArrayLike

import numpy
import datetime

from .transform import Transform
from ..__version__ import __version__


class TransformModal(Transform):
    r"""
    A class representing a reduced-parameter version of a transformation
    where the parameters are constrained to lie in a lower-dimensional
    subspace.

    Consider a transformation :math:`T` with :math:`n` parameters.
    In some applications, the parameters are assumed to evolve only
    within a subspace of dimension :math:`m` with :math:`m < n`.

    This subspace is defined by a set of basis vectors called *modes*.

    For example, suppose a transformation has 10 parameters, but only
    2 effective degrees of freedom are relevant for the application.
    A :class:`TransformModal` can then be constructed by defining
    two modes :math:`m_1` and :math:`m_2`, which are linear combinations
    of the original parameters.

    .. math::

        m_1 = a_{11} p_1 + a_{12} p_2 + \dots + a_{1n} p_n

        m_2 = a_{21} p_1 + a_{22} p_2 + \dots + a_{2n} p_n

    where :math:`a_{ij}` are the coefficients defining the linear
    combinations of the original parameters :math:`p_i`.

    The modal transformation is then parameterized by only
    :math:`m` coefficients :math:`\alpha_1, \dots, \alpha_m`
    such that the original parameters are expressed as

    .. math::

        p = \alpha_1 m_1 + \alpha_2 m_2

    .. math::

        p = M^T \alpha

    The transformation is applied by reconstructing the full parameter
    vector from the modal coefficients and evaluating the original
    transformation.

    .. important::

        Note that modifying the parameters or constants of the individual transformations
        after creating the modal transformation will affect the behavior of the modal transformation,
        since the modal transformation does not create independent copies of the parameters and constants.

        Moreover, modifying the parameters or constants of the modal transformation will
        modify the parameters and constants of the original transformation, since they are shared.

    .. warning::

        If the number of parameters of the original transformation changes,
        the modal transformation will become broken since the modes will no longer be
        compatible with the original transformation.


    Parameters
    ----------
    transform : :class:`Transform`
        The original transformation from which the modal representation
        is derived.

    modes : ArrayLike
        Basis vectors defining the parameter subspace.

        Shape ``(m, n)`` where:
        - ``m`` is the number of modes
        - ``n`` is the number of parameters of the original transformation.
    """

    def __init__(self, transform: Transform, modes: ArrayLike):
        if not isinstance(transform, Transform):
            raise TypeError(
                "The 'transform' argument must be an instance of Transform."
            )
        modes = numpy.asarray(modes, dtype=numpy.float64)
        if modes.ndim != 2:
            raise ValueError("The 'modes' argument must be a 2D array.")
        if modes.shape[1] != transform.n_params:
            raise ValueError(
                "The number of columns in 'modes' must match the number of parameters in 'transform'."
            )

        self._original_transform = transform
        self._transform_n_params = transform.n_params
        self._modes = modes

    def _raise_n_params_changed_error(self):
        if self._original_transform.n_params != self._transform_n_params:
            raise RuntimeError(
                f"TransformModal is broken because the number of parameters of the original transformation {self._original_transform.__class__} has changed. "
                f"Previous number of parameters: {self._transform_n_params}, current number of parameters: {self._original_transform.n_params}. "
                f"The modes are no longer compatible with the original transformation."
            )

    # =============================================
    # Properties
    # =============================================
    @property
    def input_dim(self) -> int:
        r"""
        [Get] The input dimension of the modal transformation.

        This is the input dimension of the original transformation.

        Returns
        -------
        int
            The input dimension of the modal transformation.
        """
        return self._original_transform.input_dim

    @property
    def output_dim(self) -> int:
        r"""
        [Get] The output dimension of the modal transformation.

        This is the output dimension of the original transformation.

        Returns
        -------
        int
            The output dimension of the modal transformation.
        """
        return self._original_transform.output_dim

    @property
    def n_params(self) -> int:
        r"""
        [Get] The number of parameters of the modal transformation.

        This is the number of modes, which is the number of rows in the
        modes matrix.

        An alias is ``n_modes``.

        Returns
        -------
        int
            The number of parameters of the modal transformation.
        """
        self._raise_n_params_changed_error()
        return self._modes.shape[0]

    @property
    def n_modes(self) -> int:
        r"""
        [Get] The number of modes of the modal transformation.

        This is the same as the number of parameters of the modal transformation.

        Returns
        -------
        int
            The number of modes of the modal transformation.
        """
        return self.n_params

    @property
    def n_constants(self) -> int:
        r"""
        [Get] The number of constants of the modal transformation.

        This is the same as the number of constants of the original transformation.

        Returns
        -------
        int
            The number of constants of the modal transformation.
        """
        self._raise_n_params_changed_error()
        return self._original_transform.n_constants

    @property
    def parameters(self) -> Optional[numpy.ndarray]:
        r"""
        [Get/Set] The parameters of the modal transformation.

        This is the vector of modal coefficients, which has length equal to the number of modes.

        Setting this property updates the parameters of the original transformation
        by reconstructing the full parameter vector from the modal coefficients and the modes.

        .. math::

            p = M^T \alpha

        where :math:`p` is the full parameter vector of the original transformation,
        :math:`M` is the modes matrix, and :math:`\alpha` is the vector of modal coefficients.

        Parameters
        ----------
        value : ArrayLike
            The new parameters of the modal transformation, which are the modal coefficients.
            Shape ``(m,)`` where ``m`` is the number of modes.

        Returns
        -------
        Optional[numpy.ndarray]
            The current parameters of the modal transformation, which are the modal coefficients.
        """
        self._raise_n_params_changed_error()
        if self._original_transform.parameters is None:
            return None
        return self._original_transform.parameters @ self._modes.T  # shape (m,)

    @parameters.setter
    def parameters(self, value: Optional[ArrayLike]):
        self._raise_n_params_changed_error()
        if value is None:
            self._original_transform.parameters = None
        else:
            value = numpy.asarray(value, dtype=numpy.float64)
            if value.ndim != 1:
                raise ValueError("The parameters must be a 1D array.")
            if value.shape[0] != self.n_params:
                raise ValueError(
                    f"The length of the parameters must be equal to the number of modes ({self.n_params})."
                )
            # Reconstruct the full parameter vector from the modal coefficients and the modes
            full_parameters = value @ self._modes  # shape (n,)
            self._original_transform.parameters = full_parameters

    @property
    def constants(self) -> Optional[numpy.ndarray]:
        r"""
        [Get/Set] The constants of the modal transformation.

        This is the same as the constants of the original transformation.

        Setting this property updates the constants of the original transformation.

        Parameters
        ----------
        value : ArrayLike
            The new constants of the modal transformation.
            Shape must match the number of constants of the original transformation.

        Returns
        -------
        Optional[numpy.ndarray]
            The current constants of the modal transformation, which are the same as
            the constants of the original transformation.
        """
        self._raise_n_params_changed_error()
        return self._original_transform.constants

    @constants.setter
    def constants(self, value: Optional[ArrayLike]):
        self._raise_n_params_changed_error()
        self._original_transform.constants = value

    def is_set(self):
        r"""
        Check if the parameters of the modal transformation are set.

        Returns
        -------
        bool
             True if the parameters of the modal transformation are set, False otherwise.
        """
        self._raise_n_params_changed_error()
        return self._original_transform.is_set()

    @property
    def modes(self) -> numpy.ndarray:
        r"""
        [Get / Set] The modes of the modal transformation.

        This is the modes matrix that defines the linear combinations of the original parameters.

        Returns
        -------
        numpy.ndarray
            The modes of the modal transformation, shape (n_modes, n_params).
        """
        self._raise_n_params_changed_error()
        return self._modes

    @modes.setter
    def modes(self, value: ArrayLike):
        self._raise_n_params_changed_error()
        value = numpy.asarray(value, dtype=numpy.float64)
        if value.ndim != 2:
            raise ValueError("The 'modes' argument must be a 2D array.")
        if value.shape[1] != self._transform_n_params:
            raise ValueError(
                "The number of columns in 'modes' must match the number of parameters in the original transformation."
            )
        if value.shape[0] == 0:
            raise ValueError(
                "The number of rows in 'modes' must be greater than 0 (at least one mode is required)."
            )
        self._modes = value

    def get_transform(self) -> Transform:
        r"""
        [Get] The original transformation from which the modal representation is derived.

        Returns
        -------
        Transform
            The original transformation.
        """
        self._raise_n_params_changed_error()
        return self._original_transform

    def __repr__(self) -> str:
        r"""
        String representation of the Transform class.

        .. code-block:: console

            {class name} [of {original class name}] with {``n_modes``} modes and {``n_constants``} constants.

        """
        self._raise_n_params_changed_error()
        return f"{self.__class__.__name__} [of {self._original_transform.__class__.__name__}] with {self.n_modes} modes and {self.n_constants} constants."

    # =============================================
    # Transformation Methods
    # =============================================
    def _transform(
        self, points: numpy.ndarray, *, dx: bool = False, dp: bool = False, **kwargs
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Apply the modal transformation to a set of input points.

        This method simply call the original transformation's ``_transform`` method,
        since the parameters of the original transformation are updated to reflect the
        modal coefficients.

        The Jacobian matrice with respect to the modal coefficients
        can be computed using the following formula

        .. math::

            \frac{\partial T}{\partial \alpha_i} = \frac{\partial T}{\partial p} \cdot M^T

        where :math:`\frac{\partial T}{\partial p}` is the Jacobian with respect
        to the original parameters, and :math:`M` is the modes matrix of shape (n_modes, n_params).

        Parameters
        ----------
        points : numpy.ndarray
            The input points to be transformed. Shape (n_points, input_dim).

        dx : bool, optional
            If True, compute the Jacobian of the transformed points with respect to the
            input points. Default is False.

        dp : bool, optional
            If True, compute the Jacobian of the transformed points with respect to the
            parameters of the transformation. Default is False.

        **kwargs
            Additional keyword arguments to be passed to the original
            transformation's ``_transform`` method.

        Returns
        -------
        Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]
            A tuple containing:

            - :obj:`transformed_points`: The transformed points of shape (n_points, output_dim).
            - :obj:`jacobian_dx`: The Jacobian matrix with respect to the input points of
              shape (n_points, output_dim, input_dim) if :obj:`dx` is True, otherwise None.
            - :obj:`jacobian_dp`: The Jacobian matrix with respect to the modal coefficients
              of the transformation of shape (n_points, output_dim, n_modes) if :obj:`dp`
              is True, otherwise None.
        """
        self._raise_n_params_changed_error()
        transformed_points, jacobian_dx, jacobian_dp_full = (
            self._original_transform._transform(points, dx=dx, dp=dp, **kwargs)
        )
        if dp and jacobian_dp_full is not None:
            # Compute the Jacobian with respect to the modal coefficients using the formula
            # jacobian_dp = jacobian_dp_full @ self._modes.T
            jacobian_dp = numpy.einsum(
                "ijk,lk->ijl", jacobian_dp_full, self._modes
            )  # shape (n_points, output_dim, n_modes)
        else:
            jacobian_dp = None

        return transformed_points, jacobian_dx, jacobian_dp

    def _inverse_transform(
        self, points: numpy.ndarray, *, dx: bool = False, dp: bool = False, **kwargs
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Apply the inverse of the modal transformation to a set of input points.

        This method delegates to the original transformation's ``_inverse_transform`` method,
        since the original parameters are already updated according to the modal coefficients.

        The Jacobian with respect to the modal coefficients can be computed as:

        .. math::

            \frac{\partial T^{-1}}{\partial \alpha_i} = \frac{\partial T^{-1}}{\partial p} \cdot M^T

        where :math:`\frac{\partial T^{-1}}{\partial p}` is the Jacobian with respect
        to the original parameters, and :math:`M` is the modes matrix of shape (n_modes, n_params).

        Parameters
        ----------
        points : numpy.ndarray
            Input points to be inverse transformed. Shape (n_points, output_dim).

        dx : bool, optional
            If True, compute the Jacobian of the inverse transformed points with respect
            to the input points. Default is False.

        dp : bool, optional
            If True, compute the Jacobian of the inverse transformed points with respect
            to the modal coefficients. Default is False.

        **kwargs
            Additional keyword arguments to be passed to the original transformation's
            `_inverse_transform` method.

        Returns
        -------
        Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]
            A tuple containing:

            - `inverse_transformed_points`: The inverse transformed points of shape (n_points, input_dim).
            - `jacobian_dx`: The Jacobian with respect to the input points, shape
              (n_points, input_dim, output_dim) if `dx=True`, otherwise None.
            - `jacobian_dp`: The Jacobian with respect to the modal coefficients, shape
              (n_points, input_dim, n_modes) if `dp=True`, otherwise None.
        """
        self._raise_n_params_changed_error()
        points_inv, jacobian_dx, jacobian_dp_full = (
            self._original_transform._inverse_transform(points, dx=dx, dp=dp, **kwargs)
        )

        if dp and jacobian_dp_full is not None:
            # Compute the Jacobian with respect to the modal coefficients using the formula
            # jacobian_dp = jacobian_dp_full @ self._modes.T
            jacobian_dp = numpy.einsum(
                "ijk,lk->ijl", jacobian_dp_full, self._modes
            )  # shape (n_points, input_dim, n_modes)
        else:
            jacobian_dp = None

        return points_inv, jacobian_dx, jacobian_dp

    # =============================================
    # I/O Methods
    # =============================================
    def to_dict(self) -> Dict[str, Any]:
        r"""
        Serialize the transformation modal to a dictionary.

        Here is an example of the dictionary structure:

        .. code-block:: python

            from pycvcam import Cv2Distortion
            from pycvcam import TransformModal
            from pycvcam import write_transform

            distortion = Cv2Distortion(...)
            distortion.parameters = numpy.array([0.1, 0.2, 0.3, 0.01, 0.5])
            modal = TransformModal(distortion, numpy.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]]))
            modal_dict = modal.to_dict()

        The content of the dict will be similar to:

        .. code-block:: json

            {
                "type": "TransformModal",
                "version": "1.3.0",
                "date": "2023-01-01T00:00:00",
                "transform": {
                    "type": "Cv2Distortion",
                    "version": "1.3.0",
                    "date": "2023-01-01T00:00:00",
                    "parameters": [0.1, 0.2, 0.3, 0.01, 0.5],
                    "constants": null
                    },
                "modes": [
                    [1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0]
                ]
            }

        .. seealso::

            - :meth:`from_dict` : Method to create a TransformModal object from a dictionary.

        Returns
        -------
        Dict[str, Any]
            A dictionary representation of the transformation.

        """
        # Create a dict containing the Transform object's data
        transform_data = {}
        transform_data["type"] = type(self).__name__
        transform_data["version"] = __version__
        transform_data["date"] = datetime.datetime.now().isoformat()
        transform_data["transform"] = self._original_transform.to_dict()
        transform_data["modes"] = self._modes.tolist()

        return transform_data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TransformModal:
        r"""
        Create a TransformModal object from a dictionary.

        The input dictionary should have the following structure:

        .. code-block:: json

            {
                "type": "TransformModal",
                "version": "1.3.0",
                "date": "2023-01-01T00:00:00",
                "transform": {
                    "type": "Cv2Distortion",
                    "version": "1.3.0",
                    "date": "2023-01-01T00:00:00",
                    "parameters": [0.1, 0.2, 0.3, 0.01, 0.5],
                    "constants": null
                    },
                "modes": [
                    [1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0]
                ]
            }

        .. seealso::

            - :meth:`to_dict` : Method to serialize the TransformModal object to a dictionary.

        Parameters
        ----------
        data : Dict[str, Any]
            A dictionary representation of the transformation.

        Returns
        -------
        :class:`TransformModal`
            A TransformModal object created from the input dictionary.

        Raises
        -------
        ValueError
            If the input dictionary does not contain the required keys or has invalid values.
        """
        if not isinstance(data, dict):
            raise TypeError(f"data must be a dictionary, got {type(data)}")

        if not "transform" in data:
            raise ValueError("Missing 'transform' key in transform data.")

        if not "type" in data:
            print(
                "[pycvcam] Missing 'type' key in transform data. Loading without type verification."
            )

        if "type" in data and not data["type"] == cls.__name__:
            raise ValueError(
                f"Transform type mismatch, expected {cls.__name__} but got {data['type']}"
            )

        # Create an instance of the Transform subclass
        transform_dict = data.get("transform")
        assert isinstance(transform_dict, dict), "transform must be a dictionary"

        if not "type" in transform_dict:
            raise ValueError(
                "Missing 'type' key in transform data for one of the transforms"
            )
        transform_type = transform_dict["type"]

        # Find the Transform subclass corresponding to the type
        transform_cls = cls._get_subclass(transform_type)
        transform = transform_cls.from_dict(transform_dict)

        # Get the modes
        modes = data.get("modes")
        if modes is None:
            raise ValueError("Missing 'modes' key in transform data.")
        modes = numpy.asarray(modes, dtype=numpy.float64)

        return cls(transform, modes)

    def copy(self) -> TransformModal:
        r"""
        Create a copy of the TransformModal object by copying the base transformations and the modes.

        Returns
        -------
        TransformModal
            A new TransformModal object that is a copy of the current object.
        """
        copied_transform = self._original_transform.copy()
        copied_modes = self._modes.copy()

        return TransformModal(copied_transform, copied_modes)
