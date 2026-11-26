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
from typing import Optional, Tuple, Dict, Any, ClassVar
from numpy.typing import ArrayLike

import numpy
import datetime

from .transform import Transform
from ..__version__ import __version__


class TransformMasked(Transform):
    r"""
    A class representing a reduced-parameter version of a transformation
    where some parameters are fixed to constant values.

    Consider a transformation :math:`T` with :math:`n` parameters.
    In some applications, only some of these parameters are relevant,
    while others are fixed to constant values. In this case, it is more
    convenient to work with a reduced-parameter version of the transformation
    where the irrelevant parameters are masked out and replaced by constants.

    .. important::

        Note that modifying the parameters or constants of the individual transformations
        after creating the masked transformation will affect the behavior of the masked transformation,
        since the masked transformation does not create independent copies of the parameters and constants.

        Moreover, modifying the parameters or constants of the masked transformation will
        modify the parameters and constants of the original transformation, since they are shared.

    .. warning::

        If the number of parameters of the original transformation changes,
        the masked transformation will become broken since the mask will no longer be
        compatible with the original transformation.


    Parameters
    ----------
    transform : :class:`Transform`
        The original transformation from which the masked representation
        is derived.

    mask : ArrayLike
        A boolean array of shape (n,) where n is the number of parameters of the original transformation.
        True values indicate the parameters to be included in the masked transformation,
        while False values indicate the parameters to be fixed to constants.
    """

    def __init__(self, transform: Transform, mask: ArrayLike):
        if not isinstance(transform, Transform):
            raise TypeError(
                "The 'transform' argument must be an instance of Transform."
            )
        mask = numpy.asarray(mask, dtype=bool)
        if mask.ndim != 1:
            raise ValueError("The 'mask' argument must be a 1D array.")
        if mask.shape[0] != transform.n_params:
            raise ValueError(
                "The length of 'mask' must match the number of parameters in 'transform'."
            )

        self._original_transform = transform
        self._transform_n_params = transform.n_params
        self._mask = mask

    def _raise_n_params_changed_error(self):
        if self._original_transform.n_params != self._transform_n_params:
            raise RuntimeError(
                f"TransformMasked is broken because the number of parameters of the original transformation {self._original_transform.__class__} has changed. "
                f"Previous number of parameters: {self._transform_n_params}, current number of parameters: {self._original_transform.n_params}. "
                f"The mask is no longer compatible with the original transformation."
            )

    # =============================================
    # Properties
    # =============================================
    @property
    def input_dim(self) -> int:
        r"""
        [Get] The input dimension of the masked transformation.

        This is the input dimension of the original transformation.

        Returns
        -------
        int
            The input dimension of the masked transformation.
        """
        return self._original_transform.input_dim

    @property
    def output_dim(self) -> int:
        r"""
        [Get] The output dimension of the masked transformation.

        This is the output dimension of the original transformation.

        Returns
        -------
        int
            The output dimension of the masked transformation.
        """
        return self._original_transform.output_dim

    @property
    def n_params(self) -> int:
        r"""
        [Get] The number of parameters of the masked transformation.

        This is the number of parameters that are not masked, which is the number of True values in the mask.

        Returns
        -------
        int
            The number of parameters of the masked transformation.
        """
        self._raise_n_params_changed_error()
        return self._mask.sum()

    @property
    def n_constants(self) -> int:
        r"""
        [Get] The number of constants of the masked transformation.

        This is the same as the number of constants of the original transformation.

        Returns
        -------
        int
            The number of constants of the masked transformation.
        """
        self._raise_n_params_changed_error()
        return self._original_transform.n_constants

    @property
    def parameters(self) -> Optional[numpy.ndarray]:
        r"""
        [Get/Set] The parameters of the masked transformation.

        This is the vector of parameters that are not masked,
        which are the parameters of the original transformation corresponding
        to the True values in the mask.

        Setting this property updates the parameters of the original transformation
        by reconstructing the full parameter vector.

        Parameters
        ----------
        value : ArrayLike
            The new parameters of the masked transformation.
            Shape ``(m,)`` where ``m`` is the number of parameters that are not masked.

        Returns
        -------
        Optional[numpy.ndarray]
            The current parameters of the masked transformation, which are the parameters that are not masked.
        """
        self._raise_n_params_changed_error()
        if self._original_transform.parameters is None:
            return None
        return self._original_transform.parameters[self._mask]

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
                    f"The length of the parameters must be equal to the number of parameters that are not masked ({self.n_params})."
                )
            # Reconstruct the full parameter vector from the modal coefficients and the modes
            full_parameters = (
                self._original_transform.parameters.copy()
                if self._original_transform.parameters is not None
                else numpy.zeros(self._transform_n_params, dtype=numpy.float64)
            )
            full_parameters[self._mask] = value
            self._original_transform.parameters = full_parameters

    @property
    def constants(self) -> Optional[numpy.ndarray]:
        r"""
        [Get/Set] The constants of the masked transformation.

        This is the same as the constants of the original transformation.

        Setting this property updates the constants of the original transformation.

        Parameters
        ----------
        value : ArrayLike
            The new constants of the masked transformation.
            Shape must match the number of constants of the original transformation.

        Returns
        -------
        Optional[numpy.ndarray]
            The current constants of the masked transformation, which are the same as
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
        Check if the parameters of the masked transformation are set.

        Returns
        -------
        bool
             True if the parameters of the masked transformation are set, False otherwise.
        """
        self._raise_n_params_changed_error()
        return self._original_transform.is_set()

    @property
    def mask(self) -> numpy.ndarray:
        r"""
        [Get / Set] The mask of the masked transformation.

        This is the mask that defines which parameters of the original transformation are used.

        Returns
        -------
        numpy.ndarray
            The mask of the masked transformation, shape (n_params,).
        """
        self._raise_n_params_changed_error()
        return self._mask

    @mask.setter
    def mask(self, value: ArrayLike):
        self._raise_n_params_changed_error()
        value = numpy.asarray(value, dtype=bool)
        if value.ndim != 1:
            raise ValueError("The 'mask' argument must be a 1D array.")
        if value.shape[0] != self._transform_n_params:
            raise ValueError(
                "The length of 'mask' must match the number of parameters in the original transformation."
            )

    def get_transform(self) -> Transform:
        r"""
        [Get] The original transformation from which the masked representation is derived.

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

            {class name} [of {original class name}] with {``n_params``} parameters and {``n_constants``} constants.

        """
        self._raise_n_params_changed_error()
        return f"{self.__class__.__name__} [of {self._original_transform.__class__.__name__}] with {self.n_params} parameters and {self.n_constants} constants."

    # =============================================
    # Transformation Methods
    # =============================================
    def _transform(
        self, points: numpy.ndarray, *, dx: bool = False, dp: bool = False, **kwargs
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Apply the masked transformation to a set of input points.

        This method simply call the original transformation's ``_transform`` method,
        since the parameters of the original transformation are updated to reflect the
        masked coefficients.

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
            - :obj:`jacobian_dp`: The Jacobian matrix with respect to the masked coefficients
              of the transformation of shape (n_points, output_dim, n_params) if :obj:`dp`
              is True, otherwise None.
        """
        self._raise_n_params_changed_error()
        transformed_points, jacobian_dx, jacobian_dp_full = (
            self._original_transform._transform(points, dx=dx, dp=dp, **kwargs)
        )
        if dp and jacobian_dp_full is not None:
            # Extract the columns of the full Jacobian corresponding to the masked parameters
            jacobian_dp = jacobian_dp_full[:, :, self._mask]
        else:
            jacobian_dp = None

        return transformed_points, jacobian_dx, jacobian_dp

    def _inverse_transform(
        self, points: numpy.ndarray, *, dx: bool = False, dp: bool = False, **kwargs
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Apply the inverse of the masked transformation to a set of input points.

        This method delegates to the original transformation's ``_inverse_transform`` method,
        since the original parameters are already updated according to the masked coefficients.

        Parameters
        ----------
        points : numpy.ndarray
            Input points to be inverse transformed. Shape (n_points, output_dim).

        dx : bool, optional
            If True, compute the Jacobian of the inverse transformed points with respect
            to the input points. Default is False.

        dp : bool, optional
            If True, compute the Jacobian of the inverse transformed points with respect
            to the masked coefficients. Default is False.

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
            - `jacobian_dp`: The Jacobian with respect to the masked coefficients, shape
              (n_points, input_dim, n_params) if `dp=True`, otherwise None.
        """
        self._raise_n_params_changed_error()
        points_inv, jacobian_dx, jacobian_dp_full = (
            self._original_transform._inverse_transform(points, dx=dx, dp=dp, **kwargs)
        )

        if dp and jacobian_dp_full is not None:
            # Extract the columns of the full Jacobian corresponding to the masked parameters
            jacobian_dp = jacobian_dp_full[:, :, self._mask]
        else:
            jacobian_dp = None

        return points_inv, jacobian_dx, jacobian_dp

    # =============================================
    # I/O Methods
    # =============================================
    def to_dict(self) -> Dict[str, Any]:
        r"""
        Serialize the transformation masked to a dictionary.

        Here is an example of the dictionary structure:

        .. code-block:: python

            from pycvcam import Cv2Distortion
            from pycvcam import TransformMasked
            from pycvcam import write_transform

            distortion = Cv2Distortion(...)
            distortion.parameters = numpy.array([0.1, 0.2, 0.3, 0.01, 0.5])
            masked = TransformMasked(distortion, numpy.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]]))
            masked_dict = masked.to_dict()

        The content of the dict will be similar to:

        .. code-block:: json

            {
                "type": "TransformMasked",
                "version": "1.3.0",
                "date": "2023-01-01T00:00:00",
                "transform": {
                    "type": "Cv2Distortion",
                    "version": "1.3.0",
                    "date": "2023-01-01T00:00:00",
                    "parameters": [0.1, 0.2, 0.3, 0.01, 0.5],
                    "constants": null
                    },
                "mask": [true, true, false, false, false]
            }

        .. seealso::

            - :meth:`from_dict` : Method to create a TransformMasked object from a dictionary.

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
        transform_data["mask"] = self._mask.tolist()

        return transform_data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TransformMasked:
        r"""
        Create a TransformMasked object from a dictionary.

        The input dictionary should have the following structure:

        .. code-block:: json

            {
                "type": "TransformMasked",
                "version": "1.3.0",
                "date": "2023-01-01T00:00:00",
                "transform": {
                    "type": "Cv2Distortion",
                    "version": "1.3.0",
                    "date": "2023-01-01T00:00:00",
                    "parameters": [0.1, 0.2, 0.3, 0.01, 0.5],
                    "constants": null
                    },
                "mask": [true, true, false, false, false]
            }

        .. seealso::

            - :meth:`to_dict` : Method to serialize the TransformMasked object to a dictionary.

        Parameters
        ----------
        data : Dict[str, Any]
            A dictionary representation of the transformation.

        Returns
        -------
        :class:`TransformMasked`
            A TransformMasked object created from the input dictionary.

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

        # Get the mask
        mask = data.get("mask")
        if mask is None:
            raise ValueError("Missing 'mask' key in transform data.")
        mask = numpy.asarray(mask, dtype=bool)

        return cls(transform, mask)

    def copy(self) -> TransformMasked:
        r"""
        Create a copy of the TransformMasked object by copying the base transformations and the mask.

        Returns
        -------
        TransformMasked
            A new TransformMasked object that is a copy of the current object.
        """
        copied_transform = self._original_transform.copy()
        copied_mask = self._mask.copy()

        return TransformMasked(copied_transform, copied_mask)
