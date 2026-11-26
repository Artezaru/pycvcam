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


class TransformComposition(Transform):
    r"""
    A class representing the composition of several transformations.

    This class allows multiple transformations to be combined into a
    single transformation that applies them sequentially to input points.

    Let :math:`T_1, T_2, \dots, T_n` be a sequence of transformations.
    The composed transformation is defined as

    .. math::

        T_{\text{composed}} = T_n \circ T_{n-1} \circ \dots \circ T_2 \circ T_1

    which means that the transformations are applied in the following order:

    .. math::

        X_1 = T_1(X_I)

        X_2 = T_2(X_1)

        \dots

        X_O = T_n(X_{n-1})

    where :math:`X_I` are the input points and :math:`X_O` are the output points.

    The parameters and constants of the composed transformation are obtained
    by concatenating the parameters and constants of the individual
    transformations.

    The Jacobians of the composed transformation are computed using the
    chain rule, combining the Jacobians of each transformation in the
    composition.

    .. warning::

        Note that modifying the parameters or constants of the individual transformations
        after creating the composition will affect the behavior of the composed transformation,
        since the composition does not create independent copies of the parameters and constants.

        Moreover, modifying the parameters or constants of the composed transformation will
        modify the parameters and constants of the individual transformations, since they are shared.


    Parameters
    ----------
    transforms : list[:class:`Transform`]
        A list of transformations to compose. The transformations are applied
        sequentially in the order they appear in the list.
    """

    def __init__(self, transforms: List[Transform]):
        if not isinstance(transforms, list):
            raise TypeError(f"transforms must be a list, got {type(transforms)}")
        if len(transforms) == 0:
            raise ValueError("transforms list cannot be empty")
        if not all(isinstance(t, Transform) for t in transforms):
            raise TypeError("All elements in transforms must be instances of Transform")
        for index in range(len(transforms) - 1):
            if transforms[index].output_dim != transforms[index + 1].input_dim:
                raise ValueError(
                    f"Output dimension of transform at index {index} ({transforms[index].output_dim}) does not match input dimension of transform at index {index + 1} ({transforms[index + 1].input_dim})"
                )

        self._original_transforms = transforms

    # =============================================
    # Properties
    # =============================================
    @property
    def input_dim(self) -> int:
        r"""
        [Get] The input dimension of the composed transformation.

        This is the input dimension of the first transformation in the composition.

        Returns
        -------
        int
            The input dimension of the composed transformation.
        """
        return self._original_transforms[0].input_dim

    @property
    def output_dim(self) -> int:
        r"""
        [Get] The output dimension of the composed transformation.

        This is the output dimension of the last transformation in the composition.

        Returns
        -------
        int
            The output dimension of the composed transformation.
        """
        return self._original_transforms[-1].output_dim

    @property
    def n_params(self) -> int:
        r"""
        [Get] The total number of parameters of the composed transformation.

        the sum of the number of parameters of the individual transformations.

        Returns
        -------
        int
            The total number of parameters of the composed transformation.
        """
        return sum(t.n_params for t in self._original_transforms)

    @property
    def n_constants(self) -> int:
        r"""
        [Get] The total number of constants of the composed transformation.

        This is the sum of the number of constants of the individual transformations.

        Returns
        -------
        int
            The total number of constants of the composed transformation.
        """
        return sum(t.n_constants for t in self._original_transforms)

    @property
    def parameters(self) -> Optional[numpy.ndarray]:
        r"""
        [Get/Set] The parameters of the composed transformation.

        This is the concatenation of the parameters of the individual transformations
        in the order they are applied.


        Parameters
        ----------
        value : Optional[ArrayLike]
            The parameters to set for the composed transformation.
            This should be a 1D array containing the concatenated parameters of the
            individual transformations.


        Returns
        -------
        Optional[numpy.ndarray]
            The parameters of the composed transformation as a 1D numpy array,
            or None if any of the individual transformations has parameters set to None.
        """
        if any(t.parameters is None for t in self._original_transforms):
            return None

        parameters = []
        for t in self._original_transforms:
            parameters.append(t.parameters)
        return numpy.concatenate(parameters)

    @parameters.setter
    def parameters(self, value: Optional[ArrayLike]) -> None:
        if value is None:
            for t in self._original_transforms:
                t.parameters = None
            return

        value = numpy.asarray(value, dtype=numpy.float64)
        if value.ndim != 1:
            raise ValueError(f"parameters must be a 1D array, got {value.ndim}D array")
        if value.size != self.n_params:
            raise ValueError(f"Expected {self.n_params} parameters, got {value.size}")

        index = 0
        for t in self._original_transforms:
            n_params = t.n_params
            if n_params > 0:
                t.parameters = value[index : index + n_params]
                index += n_params

    @property
    def constants(self) -> Optional[numpy.ndarray]:
        r"""
        [Get/Set] The constants of the composed transformation.

        This is the concatenation of the constants of the individual transformations
        in the order they are applied.


        Parameters
        ----------
        value : Optional[ArrayLike]
            The constants to set for the composed transformation. This should be a 1D
            array containing the concatenated constants of the individual transformations.

        Returns
        -------
        Optional[numpy.ndarray]
            The constants of the composed transformation as a 1D numpy array, or None
            if any of the individual transformations has constants set to None.
        """
        if any(t.constants is None for t in self._original_transforms):
            return None

        constants = []
        for t in self._original_transforms:
            constants.append(t.constants)
        return numpy.concatenate(constants)

    @constants.setter
    def constants(self, value: Optional[ArrayLike]) -> None:
        if value is None:
            for t in self._original_transforms:
                t.constants = None
            return

        value = numpy.asarray(value, dtype=numpy.float64)
        if value.ndim != 1:
            raise ValueError(f"constants must be a 1D array, got {value.ndim}D array")
        if value.size != self.n_constants:
            raise ValueError(f"Expected {self.n_constants} constants, got {value.size}")

        index = 0
        for t in self._original_transforms:
            n_constants = t.n_constants
            if n_constants > 0:
                t.constants = value[index : index + n_constants]
                index += n_constants

    def get_transforms(self) -> List[Transform]:
        r"""
        Get the list of individual transformations in the composition.

        Returns
        -------
        List[Transform]
            A list of the individual transformations in the composition.
        """
        return self._original_transforms

    @property
    def n_transforms(self) -> int:
        r"""
        [Get] The number of individual transformations in the composition.

        Returns
        -------
        int
            The number of individual transformations in the composition.
        """
        return len(self._original_transforms)

    def get_transform(self, index: int) -> Transform:
        r"""
        Get the individual transformation at the specified index in the composition.

        Parameters
        ----------
        index : int
            The index of the transformation to retrieve. The index should be in the range [0, n_transforms - 1].

        Returns
        -------
        Transform
            The individual transformation at the specified index.

        Raises
        ------
        IndexError
            If the index is out of range.
        """
        if index < 0 or index >= len(self._original_transforms):
            raise IndexError(
                f"Index {index} is out of range for transforms list of length {len(self._original_transforms)}"
            )
        return self._original_transforms[index]

    def is_set(self) -> bool:
        r"""
        Check if all the parameters of the individual transformations in the
        composition are set.

        Returns
        -------
        bool
            True if all the parameters of the individual transformations
            are set, False otherwise.
        """
        return all(t.is_set() for t in self._original_transforms)

    def __repr__(self) -> str:
        r"""
        String representation of the Transform class.

        .. code-block:: console

            {class name} with {``n_params``} parameters and {``n_constants``} constants.
            |   {transform 1 class name} with {``n_params``} parameters and {``n_constants``} constants.
            |   Parameters: {parameters}
            |   Constants: {constants}
            |   {transform 2 class name} with {``n_params``} parameters and {``n_constants``} constants.
            |   Parameters: {parameters}
            |   Constants: {constants}

        Returns
        -------
        str
            A string representation of the transformation.
        """
        lines = []
        lines.append(
            f"{type(self).__name__} with {self.n_params} parameters and {self.n_constants} constants."
        )
        for t in self._original_transforms:
            lines.append(
                f"  {type(t).__name__} with {t.n_params} parameters and {t.n_constants} constants."
            )
            lines.append(f"    Parameters: {t.parameters}")
            lines.append(f"    Constants: {t.constants}")

        return "\n".join(lines)

    # =============================================
    # Transformation Methods
    # =============================================
    def _transform(
        self,
        points: ArrayLike,
        *,
        dx: bool = False,
        dp: bool = False,
        list_kwargs: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Apply the composed transformation to the given points.

        This method applies the individual transformations sequentially to the input points,
        and computes the Jacobian matrices using the chain rule of differentiation.


        Parameters
        ----------
        points : ArrayLike
            The input points to be transformed. Shape (n_points, input_dim).

        dx : bool, optional
            If True, compute the Jacobian of the transformed points with respect to the
            input points. Default is False.

        dp : bool, optional
            If True, compute the Jacobian of the transformed points with respect to the
            parameters of the transformation. Default is False.

        list_kwargs : Optional[List[Dict[str, Any]]], optional
            A list of dictionaries containing additional keyword arguments for each
            individual transformation.
            Default is None. If provided, the length of the list must be equal to the number
            of transformations in the composition, and each dictionary will be passed as
            keyword arguments to the corresponding transformation in the sequence.

        Returns
        -------
        Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]
            A tuple containing:

            - :obj:`transformed_points`: The transformed points of shape (n_points, output_dim).
            - :obj:`jacobian_dx`: The Jacobian matrix with respect to the input points of
              shape (n_points, output_dim, input_dim) if :obj:`dx` is True, otherwise None.
            - :obj:`jacobian_dp`: The Jacobian matrix with respect to the parameters of
              the transformation of shape (n_points, output_dim, n_params) if :obj:`dp`
              is True, otherwise None.

        """
        output_points = points
        jacobian_dx = None
        jacobian_dp = None
        is_first = True

        for i, t in enumerate(self._original_transforms):
            kwargs = list_kwargs[i] if list_kwargs is not None else {}
            output_points, jacobian_dx_i, jacobian_dp_i = t._transform(
                output_points, dx=dx or (dp and not is_first), dp=dp, **kwargs
            )
            if dx:
                if is_first:
                    jacobian_dx = jacobian_dx_i
                else:
                    jacobian_dx = numpy.einsum(
                        "...ik,...kj->...ij", jacobian_dx_i, jacobian_dx
                    )
            if dp:
                if is_first:
                    jacobian_dp = jacobian_dp_i
                else:
                    # Chain rule for parameters: dT/dp = dT/dT_prev * dT_prev/dp + dT/dp (if T has its own parameters)
                    jacobian_dp = numpy.einsum(
                        "...ik,...kj->...ij", jacobian_dx_i, jacobian_dp
                    )
                    if jacobian_dp_i is not None:
                        # If the current transformation has its own parameters, concatenate them to the existing Jacobian with respect to parameters
                        if jacobian_dp is not None:
                            jacobian_dp = numpy.concatenate(
                                [jacobian_dp, jacobian_dp_i], axis=-1
                            )
                        else:
                            jacobian_dp = jacobian_dp_i
            is_first = False

        return output_points, jacobian_dx, jacobian_dp

    def _inverse_transform(
        self,
        points: ArrayLike,
        *,
        dx: bool = False,
        dp: bool = False,
        list_kwargs: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Apply the inverse of the composed transformation to the given points.

        This method applies the inverse of the individual transformations sequentially
        to the input points in reverse order, and computes the Jacobian matrices using
        the chain rule of differentiation.

        Parameters
        ----------
        points : ArrayLike
            The input points to be transformed. Shape (n_points, output_dim).

        dx : bool, optional
            If True, compute the Jacobian of the transformed points with respect to the
            input points. Default is False.

        dp : bool, optional
            If True, compute the Jacobian of the transformed points with respect to the
            parameters of the transformation. Default is False.

        list_kwargs : Optional[List[Dict[str, Any]]], optional
            A list of dictionaries containing additional keyword arguments for each
            individual transformation.
            Default is None. If provided, the length of the list must be equal to the
            number of transformations in the composition, and each dictionary will be
            passed as keyword arguments to the corresponding transformation in reverse
            order in the sequence.


        Returns
        -------
        Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]
            A tuple containing:

            - :obj:`transformed_points`: The transformed points of shape (n_points, input_dim).
            - :obj:`jacobian_dx`: The Jacobian matrix with respect to the input points
              of shape (n_points, input_dim, output_dim) if :obj:`dx` is True, otherwise None.
            - :obj:`jacobian_dp`: The Jacobian matrix with respect to the parameters of
              the transformation of shape (n_points, input_dim, n_params) if :obj:`dp` is
              True, otherwise None.

        """
        output_points = points
        jacobian_dx = None
        jacobian_dp = None
        is_first = True

        for i, t in enumerate(reversed(self._original_transforms)):
            kwargs = list_kwargs[-(i + 1)] if list_kwargs is not None else {}
            output_points, jacobian_dx_i, jacobian_dp_i = t._inverse_transform(
                output_points, dx=dx or (dp and not is_first), dp=dp, **kwargs
            )
            if dx:
                if is_first:
                    jacobian_dx = jacobian_dx_i
                else:
                    jacobian_dx = numpy.einsum(
                        "...ik,...kj->...ij", jacobian_dx_i, jacobian_dx
                    )
            if dp:
                if is_first:
                    jacobian_dp = jacobian_dp_i
                else:
                    # Chain rule for parameters: dT_inv/dp = dT_inv/dT_prev * dT_prev/dp + dT_inv/dp (if T has its own parameters)
                    jacobian_dp = numpy.einsum(
                        "...ik,...kj->...ij", jacobian_dx_i, jacobian_dp
                    )
                    if jacobian_dp_i is not None:
                        # If the current transformation has its own parameters, concatenate them to the existing Jacobian with respect to parameters
                        if jacobian_dp is not None:
                            jacobian_dp = numpy.concatenate(
                                [jacobian_dp, jacobian_dp_i], axis=-1
                            )
                        else:
                            jacobian_dp = jacobian_dp_i
            is_first = False

        return output_points, jacobian_dx, jacobian_dp

    # =============================================
    # I/O Methods
    # =============================================
    def to_dict(self) -> Dict[str, Any]:
        r"""
        Serialize the transformation composition to a dictionary.

        Here is an example of the dictionary structure:

        .. code-block:: python

            from pycvcam import Cv2Distortion
            from pycvcam import TransformComposition
            from pycvcam import write_transform

            distortion = Cv2Distortion(...)
            distortion.parameters = numpy.array([0.1, 0.2, 0.3, 0.01, 0.5])
            composition = TransformComposition([distortion, distortion.copy()])
            composition_dict = composition.to_dict()

        The content of the dict will be similar to:

        .. code-block:: json

            {
                "type": "TransformComposition",
                "version": "1.3.0",
                "date": "2023-01-01T00:00:00",
                "transforms": [
                    {
                        "type": "Cv2Distortion",
                        "version": "1.3.0",
                        "date": "2023-01-01T00:00:00",
                        "parameters": [0.1, 0.2, 0.3, 0.01, 0.5],
                        "constants": null
                    },
                    {
                        "type": "Cv2Distortion",
                        "version": "1.3.0",
                        "date": "2023-01-01T00:00:00",
                        "parameters": [0.1, 0.2, 0.3, 0.01, 0.5],
                        "constants": null
                    }
                ]
            }

        .. seealso::

            - :meth:`from_dict` : Method to create a TransformComposition object from a dictionary.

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
        transform_data["transforms"] = [t.to_dict() for t in self._original_transforms]

        return transform_data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TransformComposition:
        r"""
        Create a TransformComposition object from a dictionary.

        The input dictionary should have the following structure:

        .. code-block:: json

            {
                "type": "TransformComposition",
                "version": "1.3.0",
                "date": "2023-01-01T00:00:00",
                "transforms": [
                    {
                        "type": "Cv2Distortion",
                        "version": "1.3.0",
                        "date": "2023-01-01T00:00:00",
                        "parameters": [0.1, 0.2, 0.3, 0.01, 0.5],
                        "constants": null
                    },
                    {
                        "type": "Cv2Distortion",
                        "version": "1.3.0",
                        "date": "2023-01-01T00:00:00",
                        "parameters": [0.1, 0.2, 0.3, 0.01, 0.5],
                        "constants": null
                    }
                ]
            }


        .. seealso::

            - :meth:`to_dict` : Method to serialize the TransformComposition object to a dictionary.

        Parameters
        ----------
        data : Dict[str, Any]
            A dictionary representation of the transformation.

        Returns
        -------
        :class:`TransformComposition`
            A TransformComposition object created from the input dictionary.

        Raises
        -------
        ValueError
            If the input dictionary does not contain the required keys or has invalid values.
        """
        if not isinstance(data, dict):
            raise TypeError(f"data must be a dictionary, got {type(data)}")

        if not "transforms" in data:
            raise ValueError("Missing 'transforms' key in transform data.")

        if not "type" in data:
            print(
                "[pycvcam] Missing 'type' key in transform data. Loading without type verification."
            )

        if "type" in data and not data["type"] == cls.__name__:
            raise ValueError(
                f"Transform type mismatch, expected {cls.__name__} but got {data['type']}"
            )

        # Create an instance of the Transform subclass
        transforms_list = data.get("transforms")
        assert isinstance(transforms_list, list), "transforms must be a list"
        transforms = []
        for transform_data in transforms_list:
            if not isinstance(transform_data, dict):
                raise ValueError("Each transform in transforms must be a dictionary")
            if not "type" in transform_data:
                raise ValueError(
                    "Missing 'type' key in transform data for one of the transforms"
                )
            transform_type = transform_data["type"]

            # Find the Transform subclass corresponding to the type
            transform_cls = cls._get_subclass(transform_type)
            transform = transform_cls.from_dict(transform_data)
            transforms.append(transform)

        return cls(transforms)

    def copy(self) -> TransformComposition:
        r"""
        Create a copy of the TransformComposition object by copying each of the
        individual transformations in the composition.

        Returns
        -------
        TransformComposition
            A new TransformComposition object that is a copy of the current object.
        """
        copied_transforms = [t.copy() for t in self._original_transforms]
        return TransformComposition(copied_transforms)
