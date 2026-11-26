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
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, List, ClassVar, Any
from numpy.typing import ArrayLike

import numpy
import datetime
import json

from .transform_result import TransformResult
from ..__version__ import __version__


class Transform(ABC):
    r"""
    Abstract base class representing a parametric transformation that maps
    points from an input space to an output space.

    A transformation maps points :math:`\vec{X}_I \in \mathbb{R}^{\text{input dim}}`
    to points :math:`\vec{X}_O \in \mathbb{R}^{\text{output dim}}`:

    .. math::

        \vec{X}_O = T(\vec{X}_I, \lambda_1, \lambda_2, \ldots, \lambda_{n_{\text{params}}})

    where :math:`\vec{X}_I` are the input points, :math:`\vec{X}_O` are the output
    points, and :math:`\{\lambda_i\}` are the parameters of the transformation.

    A transformation is defined by:

    - a set of ``n_params`` parameters that define the transformation and may be optimized,
    - a set of ``n_constants`` constants that remain fixed and are not part of the optimization
      variables (no Jacobian is computed with respect to these constants).

    This class defines the common interface for all transformations used in
    ``pycvcam``. Typical subclasses include:

    - :class:`pycvcam.Extrinsic` for extrinsic transformations,
    - :class:`pycvcam.Distortion` for distortion transformations,
    - :class:`pycvcam.Intrinsic` for intrinsic transformations.

    Methods to implement
    ---------------------

    Subclasses must implement the following methods and properties:

    - ``_transform`` (method):
        Apply the transformation to points of shape ``(..., input_dim)`` and
        return the transformed points of shape ``(..., output_dim)``. Jacobian
        matrices may optionally be returned.

    - ``_inverse_transform`` (method):
        Apply the inverse transformation to points of shape
        ``(..., output_dim)`` and return the transformed points of shape
        ``(..., input_dim)``. Jacobian matrices may optionally be returned.

    - ``input_dim`` (property):
        Dimension of the input points (e.g. ``2`` for 2D points).

    - ``output_dim`` (property):
        Dimension of the output points.

    - ``n_params`` (property):
        Number of parameters of the transformation.

    - ``n_constants`` (property):
        Number of constants of the transformation.

    The following attributes and methods are optional and may be overridden to
    provide additional information about the transformation:

    - ``parameters`` (property and setter):
        Parameters of the transformation as a 1D numpy array of shape
        ``(n_params,)``. If the transformation has no parameters the array has
        shape ``(0,)``. If parameters are not yet initialized, the value may be
        ``None``. For a zero-parameter transformation, this property should return an
        empty array of shape (0,) instead of None.

    - ``constants`` (property and setter):
        Constants of the transformation as a 1D numpy array of shape
        ``(n_constants,)``. If the transformation has no constants the array has
        shape ``(0,)``. If constants are not yet initialized, the value may be
        ``None``. For a zero-constant transformation, this property should return an
        empty array of shape (0,) instead of None.

    - ``parameter_names`` (property):
        Names of the parameters as a list of strings. The default is
        ``[p_0, p_1, ..., p_{n_params-1}]``.

    - ``constant_names`` (property):
        Names of the constants as a list of strings. The default is
        ``[c_0, c_1, ..., c_{n_constants-1}]``.

    - ``is_set`` (method):
        Returns whether the transformation parameters and constants have been
        initialized.

    - ``_result_class`` (class attribute):
        Class used to represent the result of the transformation. Must be a
        subclass of :class:`pycvcam.TransformResult`.

    - ``_inverse_result_class`` (class attribute):
        Class used to represent the result of the inverse transformation.

    - ``_get_jacobian_shorthands`` (method):
        Dictionary defining shorthand notations for views of the Jacobian
        matrix with respect to parameters.

    - ``_get_transform_aliases`` (method):
        Dictionary defining aliases for parameter names in the forward
        transformation.

    - ``_get_inverse_transform_aliases`` (method):
        Dictionary defining aliases for parameter names in the inverse
        transformation.

    More details on the transformation interface are provided in the
    :meth:`pycvcam.Transform.transform` and
    :meth:`pycvcam.Transform.inverse_transform` methods.

    .. seealso::

        - :meth:`pycvcam.Transform.transform`
        - :meth:`pycvcam.Transform.inverse_transform`
        - :class:`pycvcam.TransformResult`

    """

    __slots__ = ["_parameters", "_constants"]

    _result_class: ClassVar[type] = TransformResult
    _inverse_result_class: ClassVar[type] = TransformResult
    _subclass_registry: ClassVar[Dict[str, type]] = {}

    def __init__(
        self,
        parameters: Optional[ArrayLike] = None,
        constants: Optional[ArrayLike] = None,
    ):
        self.parameters = parameters
        self.constants = constants

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.__name__ in cls._subclass_registry:
            raise ValueError(
                f"A subclass of Transform with name '{cls.__name__}' is already registered."
            )
        cls._subclass_registry[cls.__name__] = cls

    # =============================================
    # Class registry methods
    # =============================================
    @classmethod
    def _get_subclass(cls, name: str) -> type:
        r"""
        Get a subclass of Transform by its name.

        Parameters
        ----------
        name : str
            The name of the subclass to retrieve.

        Returns
        -------
        type
            The subclass of Transform with the given name.

        Raises
        ------
        ValueError
            If no subclass with the given name is found.
        """
        if name not in cls._subclass_registry:
            raise ValueError(f"No subclass of Transform found with name '{name}'")
        return cls._subclass_registry[name]

    # =============================================
    # Properties for Transform Class
    # =============================================
    @property
    def result_class(self) -> type:
        r"""
        [Get] the class used for the result of the transformation.

        Returns
        -------
        type
            The class used for the result of the transformation.

        """
        if not issubclass(self._result_class, TransformResult):
            raise TypeError(
                f"result_class must be a subclass of TransformResult, got {self._result_class}"
            )
        return self._result_class

    @property
    def inverse_result_class(self) -> type:
        r"""
        [Get] the class used for the result of the inverse transformation.

        Returns
        -------
        type
            The class used for the result of the inverse transformation.
        """
        if not issubclass(self._inverse_result_class, TransformResult):
            raise TypeError(
                f"inverse_result_class must be a subclass of TransformResult, got {self._inverse_result_class}"
            )
        return self._inverse_result_class

    @property
    @abstractmethod
    def input_dim(self) -> int:
        r"""
        [Get] the input dimension of the transformation.

        Returns
        -------
        int
            The number of dimensions of the input points.

        Raises
        -------
        NotImplementedError
            If the input dimension is not defined in the subclass.
        """
        raise NotImplementedError("Subclasses must implement the input_dim property.")

    @property
    @abstractmethod
    def output_dim(self) -> int:
        r"""
        [Get] the output dimension of the transformation.

        Returns
        -------
        int
            The number of dimensions of the output points.

        Raises
        -------
        NotImplementedError
            If the output dimension is not defined in the subclass.
        """
        raise NotImplementedError("Subclasses must implement the output_dim property.")

    @property
    def parameters(self) -> Optional[numpy.ndarray]:
        r"""
        [Get/Set] the parameters of the transformation.

        The parameters must be a 1-D numpy array of shape (``n_params``,) where
        ``n_params`` is the number of parameters of the transformation.

        If the transformation is not set, this property return None.

        .. note::

            If the transformation does not have parameters, this property should
            return an array of shape (0,).


        Parameters
        ----------
        value : Optional[ArrayLike]
            The parameters of the transformation as a 1-D numpy array.


        Returns
        -------
        Optional[numpy.ndarray]
            The parameters of the transformation.


        Raises
        -------
        ValueError
            If the parameters are not a 1-D numpy array.

        """
        if self._parameters is None and self.n_params == 0:
            return numpy.zeros((0,), dtype=numpy.float64)
        return self._parameters

    @parameters.setter
    def parameters(self, value: Optional[ArrayLike]) -> None:
        if value is None:
            self._parameters = None
        else:
            parameters = numpy.asarray(value, dtype=numpy.float64)
            if parameters.ndim != 1:
                raise ValueError(
                    f"Parameters must be a 1-D numpy array, got shape {parameters.shape}"
                )
            if parameters.size != self.n_params:
                raise ValueError(
                    f"Parameters must have size {self.n_params}, got size {parameters.size}"
                )
            self._parameters = parameters

    @property
    def constants(self) -> Optional[numpy.ndarray]:
        r"""
        [Get/Set] to return the constants of the transformation.

        The constants must be a 1-D float numpy array of shape (``n_constants``,)
        where ``n_constants`` is the number of constants of the transformation.

        If the transformation is not set, this property return None.

        .. note::

            If the transformation does not have constants, this property should
            return an array of shape (0,).


        Parameters
        ----------
        value : Optional[ArrayLike]
            The constants of the transformation as a 1-D numpy array.

        Returns
        -------
        Optional[numpy.ndarray]
            The constants of the transformation.

        Raises
        ------
        ValueError
            If the constants are not a 1-D numpy array.

        """
        if self._constants is None and self.n_constants == 0:
            return numpy.zeros((0,), dtype=numpy.float64)
        return self._constants

    @constants.setter
    def constants(self, value: Optional[ArrayLike]) -> None:
        if value is None:
            self._constants = None
        else:
            constants = numpy.asarray(value, dtype=numpy.float64)
            if constants.ndim != 1:
                raise ValueError(
                    f"Constants must be a 1-D numpy array, got shape {constants.shape}"
                )
            if constants.size != self.n_constants:
                raise ValueError(
                    f"Constants must have size {self.n_constants}, got size {constants.size}"
                )
            self._constants = constants

    @property
    @abstractmethod
    def n_params(self) -> int:
        r"""
        [Get] the number of parameters of the transformation.

        Returns
        -------
        int
            The number of parameters of the transformation.
        """
        raise NotImplementedError("Subclasses must implement the n_params property.")

    @property
    @abstractmethod
    def n_constants(self) -> int:
        r"""
        [Get] the number of constants of the transformation.

        Returns
        -------
        int
            The number of constants of the transformation.

        """
        raise NotImplementedError("Subclasses must implement the n_constants property.")

    @property
    def parameter_names(self) -> List[str]:
        r"""
        [Get] the names of the parameters of the transformation.

        The names is a list of strings of length ``n_params`` where ``n_params`` is the
        number of parameters of the transformation.

        If the transformation does not have parameters should return an empty list.

        By default, the parameter names are generated as ``"p_0", "p_1", ..., "p_{n_params-1}"``.
        See sub-classes for more specific names.

        Returns
        -------
        List[str]
            The names of the parameters of the transformation.
        """
        return [f"p_{i}" for i in range(self.n_params)]

    @property
    def constant_names(self) -> List[str]:
        r"""
        [Get] the names of the constants of the transformation.

        The names is a list of strings of length ``n_constants`` where ``n_constants``
        is the number of constants of the transformation.

        If the transformation does not have constants should return an empty list.

        By default, the constant names are generated as ``"c_0", "c_1", ..., "c_{n_constants-1}"``.
        See sub-classes for more specific names.

        Returns
        -------
        List[str]
            The names of the constants of the transformation.
        """
        return [f"c_{i}" for i in range(self.n_constants)]

    def copy(self) -> Transform:
        r"""
        Return a deep copy of the transformation.

        Returns
        -------
        Transform
            A deep copy of the transformation,  with the same parameters and constants.

        """
        parameters = self.parameters.copy() if self.parameters is not None else None
        constants = self.constants.copy() if self.constants is not None else None
        return self.__class__(parameters=parameters, constants=constants)

    # =============================================
    # Methods for Transform Class
    # =============================================
    def _get_jacobian_shorthands(self) -> Dict[str, Tuple[int, int, Optional[str]]]:
        r"""
        Return a dictionary of short-hand notation for the Jacobian matrices.

        This dictionary can be used to add custom views of the ``jacobian_dp`` matrix with
        respect to the parameters of the transformation.

        .. code-block:: python

            {
                "dk": (0, 2, "Custom Jacobian view for two first parameters related to k1 and k2"),
                "dother": (2, 4, "Custom Jacobian view for other parameters related to k3 and k4"),
            }

        Returns
        -------
        Dict[str, Tuple[int, int, Optional[str]]]
            A dictionary where keys are names of the custom Jacobian views and values
            are tuples containing:

            - start index (int): The starting index of the parameters to include in
              the custom Jacobian view.
            - end index (int): The ending index of the parameters to include
              in the custom Jacobian view.
            - doc (Optional[str]): A documentation string for the custom Jacobian view.
        """
        return {}

    def _get_transform_aliases(self) -> List[str]:
        r"""
        Return a list of aliases for the transformed points.

        Returns
        -------
        List[str]
            A list of aliases for the transformed points.
        """
        return []

    def _get_inverse_transform_aliases(self) -> List[str]:
        r"""
        Return a list of aliases for the inverse transformed points.

        Returns
        -------
        List[str]
            A list of aliases for the inverse transformed points.
        """
        return []

    def is_set(self) -> bool:
        r"""
        Method to check if the transformation parameters and constants are set.

        .. note::

            By default return :obj:`True` if the parameters and constants are not None,
            otherwise :obj:`False`.
            Sub-classes can overwrite this method to provide a more specific check for
            the transformation parameters and constants.

        Returns
        -------
        bool
            :obj:`True` if the transformation parameters and constants are set,
            otherwise :obj:`False`.

        """
        check_params = True
        if self.parameters is None and self.n_params > 0:
            check_params = False
        if self.parameters is not None and self.parameters.shape != (self.n_params,):
            check_params = False

        check_constants = True
        if self.constants is None and self.n_constants > 0:
            check_constants = False
        if self.constants is not None and self.constants.shape != (self.n_constants,):
            check_constants = False

        return check_params and check_constants

    def __repr__(self) -> str:
        r"""
        String representation of the Transform class.

        .. code-block:: console

            {class name} with {``n_params``} parameters and {``n_constants``} constants.
            Parameters: {parameters}
            Constants: {constants}

        Returns
        -------
        str
            A string representation of the transformation.
        """
        out = f"{self.__class__.__name__} with {self.n_params} parameters and {self.n_constants} constants."
        out += f"\nParameters: {self.parameters}\nConstants: {self.constants}"
        return out

    def _return_transform_result(
        self, transform_result: TransformResult
    ) -> TransformResult:
        r"""
        Return the result of the transformation as a ``TransformResult`` object.

        This method is used to return the result of the transformation, including the
        transformed points and the Jacobian matrices if requested.

        This method also adds the custom Jacobian views to the `TransformResult` object
        using the `add_jacobian` method and the custom aliases using the `add_alias`
        method.

        Parameters
        ----------
        transform_result : :class:`TransformResult`
            The result of the transformation containing the transformed points and the
            Jacobian matrices.

        Returns
        -------
        :class:`TransformResult`
            The result of the transformation.
        """
        if not isinstance(transform_result, TransformResult):
            raise TypeError(
                f"transform_result must be an instance of TransformResult, got {type(transform_result)}"
            )

        # Add custom Jacobian views to the TransformResult object
        for name, (start, end, doc) in self._get_jacobian_shorthands().items():
            transform_result.add_jacobian(name, start, end, doc=doc)

        # Add custom aliases to the TransformResult object
        for alias in self._get_transform_aliases():
            transform_result.add_alias(alias)

        return transform_result

    def _return_inverse_transform_result(
        self, transform_result: TransformResult
    ) -> TransformResult:
        r"""
        Return the result of the inverse transformation as a ``TransformResult`` object.

        This method is used to return the result of the inverse transformation, including
        the transformed points and the Jacobian matrices if requested.

        This method also adds the custom Jacobian views to the `TransformResult` object
        using the `add_jacobian` method and the custom aliases using the `add_alias` method.

        Parameters
        ----------
        transform_result : :class:`TransformResult`
            The result of the inverse transformation containing the transformed points
            and the Jacobian matrices.

        Returns
        -------
        :class:`TransformResult`
            The result of the inverse transformation.
        """
        if not isinstance(transform_result, TransformResult):
            raise TypeError(
                f"transform_result must be an instance of TransformResult, got {type(transform_result)}"
            )

        # Add custom Jacobian views to the TransformResult object
        for name, (start, end, doc) in self._get_jacobian_shorthands().items():
            transform_result.add_jacobian(name, start, end, doc=doc)

        # Add custom aliases to the TransformResult object
        for alias in self._get_inverse_transform_aliases():
            transform_result.add_alias(alias)

        return transform_result

    # =============================================
    # To be implemented by subclasses
    # =============================================
    @abstractmethod
    def _transform(
        self, points: ArrayLike, *, dx: bool = False, dp: bool = False, **kwargs
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Apply the transformation to the given points.

        This method must be implemented by subclasses to apply the transformation to the
        input points.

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

        **kwargs
            Additional keyword arguments for the transformation.

        Returns
        -------
        Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]
            A tuple containing:

            - :obj:`transformed_points`: The transformed points of shape
              (n_points, output_dim).
            - :obj:`jacobian_dx`: The Jacobian matrix with respect to the input points
              of shape (n_points, output_dim, input_dim) if :obj:`dx` is True, otherwise
              None.
            - :obj:`jacobian_dp`: The Jacobian matrix with respect to the parameters of
              the transformation of shape (n_points, output_dim, n_params) if :obj:`dp`
              is True, otherwise None.
        """
        raise NotImplementedError("Subclasses must implement the _transform method.")

    @abstractmethod
    def _inverse_transform(
        self, points: ArrayLike, *, dx: bool = False, dp: bool = False, **kwargs
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Apply the inverse transformation to the given points.

        This method must be implemented by subclasses to apply the inverse transformation
        to the input points.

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

        **kwargs
            Additional keyword arguments for the transformation.

        Returns
        -------
        Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]
            A tuple containing:

            - :obj:`transformed_points`: The transformed points of shape (n_points, input_dim).
            - :obj:`jacobian_dx`: The Jacobian matrix with respect to the input points
              of shape (n_points, input_dim, output_dim) if :obj:`dx` is True, otherwise
              None.
            - :obj:`jacobian_dp`: The Jacobian matrix with respect to the parameters of
              the transformation of shape (n_points, input_dim, n_params) if :obj:`dp`
              is True, otherwise None.
        """
        raise NotImplementedError(
            "Subclasses must implement the _inverse_transform method."
        )

    # =============================================
    # Transformation Methods
    # =============================================
    def transform(
        self,
        points: ArrayLike,
        *,
        transpose: bool = False,
        dx: bool = False,
        dp: bool = False,
        **kwargs,
    ) -> TransformResult:
        r"""
        Apply the transformation to the given points from input space to output space.

        The input points are assumed to have shape ``(..., input_dim)`` or ``(input_dim, ...)``
        depending on the ``transpose`` flag.

        The output points will have shape ``(..., output_dim)`` if ``transpose=False``,
        or ``(output_dim, ...)`` if ``transpose=True``.

        .. note::

            The input ``points`` are automatically converted to a NumPy array of type ``float64``.


        Parameters
        ----------
        points : ArrayLike
            Input points to be transformed. Shape ``(..., input_dim)`` or
            ``(input_dim, ...)`` if ``transpose=True``.

        transpose : bool, optional
            If True, the input points are transposed to shape ``(input_dim, ...)``.
            Default is False.

        dx : bool, optional
            If True, compute the Jacobian with respect to the input points. Default is False.

        dp : bool, optional
            If True, compute the Jacobian with respect to the parameters. Default is False.

        **kwargs
            Additional arguments passed to the underlying ``_transform`` method.


        Returns
        -------
        :class:`TransformResult`
            Contains the transformed points and the Jacobian matrices (if requested).


        Jacobians
        ---------
        Two Jacobian matrices can optionally be computed:

        - ``dx``: Jacobian of the transformed points with respect to the input points.
          Shape: ``(..., output_dim, input_dim)``
          Example:

            .. code-block:: python

                jacobian_dx[..., 0, 0]  # ∂X_o/∂X_i
                jacobian_dx[..., 0, 1]  # ∂X_o/∂Y_i
                jacobian_dx[..., 1, 0]  # ∂Y_o/∂X_i
                jacobian_dx[..., 1, 1]  # ∂Y_o/∂Y_i

        - ``dp``: Jacobian of the transformed points with respect to the transformation parameters.
          Shape: ``(..., output_dim, n_params)``
          Example:

            .. code-block:: python

                jacobian_dp[..., 0, 0]  # ∂X_o/∂λ_1
                jacobian_dp[..., 0, 1]  # ∂X_o/∂λ_2
                jacobian_dp[..., 1, 0]  # ∂Y_o/∂λ_1
                jacobian_dp[..., 1, 1]  # ∂Y_o/∂λ_2

        The Jacobians are only computed if ``dx`` or ``dp`` are True.


        Developer Notes
        ----------------
        Subclasses must implement the ``_transform`` method. This method should:

        1. Accept a NumPy array of shape ``(n_points, input_dim)``.
        2. Return three arrays:

            - ``transformed_points``: shape ``(n_points, output_dim)``.
            - ``jacobian_dx``: shape ``(n_points, output_dim, input_dim)`` if ``dx=True``, else None.
            - ``jacobian_dp``: shape ``(n_points, output_dim, n_params)`` if ``dp=True``, else None.

        """
        # Check the boolean flags
        if not isinstance(dx, bool):
            raise TypeError(f"dx must be a boolean, got {type(dx)}")
        if not isinstance(dp, bool):
            raise TypeError(f"dp must be a boolean, got {type(dp)}")
        if not isinstance(transpose, bool):
            raise TypeError(f"transpose must be a boolean, got {type(transpose)}")

        # Check if the transformation is set
        if not self.is_set():
            raise ValueError(
                "Transformation parameters are not set. Please set the parameters before transforming points."
            )

        # Convert input points to float
        points = numpy.asarray(points, dtype=numpy.float64)

        # Check the shape of the input points
        if points.ndim < 2:
            raise ValueError(
                f"Input points must have at least 2 dimensions, got {points.ndim} dimensions."
            )

        # Transpose the input points if requested
        if transpose:
            points = numpy.moveaxis(
                points, 0, -1
            )  # (input_dim, ...) -> (..., input_dim)

        # Save the shape of the input points
        shape = points.shape  # (..., input_dim)

        # Check the last dimension of the input points
        if shape[-1] != self.input_dim:
            raise ValueError(
                f"Input points must have {self.input_dim} dimensions, got {shape[-1]} dimensions."
            )

        # Flatten the input points to 2D for processing
        points = points.reshape(
            -1, self.input_dim
        )  # (..., input_dim) -> (Npoints, input_dim)

        # Apply the transformation
        transformed_points, jacobian_dx, jacobian_dp = self._transform(
            points, dx=dx, dp=dp, **kwargs
        )  # (Npoints, output_dim), (Npoints, output_dim, input_dim), (Npoints, output_dim, Nparams)

        # Reshape the transformed points to the original shape
        transformed_points = transformed_points.reshape(
            *shape[:-1], self.output_dim
        )  # (Npoints, output_dim) -> (..., output_dim)
        jacobian_dx = (
            jacobian_dx.reshape(*shape[:-1], self.output_dim, self.input_dim)
            if jacobian_dx is not None
            else None
        )  # (Npoints, output_dim, input_dim) -> (..., output_dim, input_dim)
        jacobian_dp = (
            jacobian_dp.reshape(*shape[:-1], self.output_dim, self.n_params)
            if jacobian_dp is not None
            else None
        )  # (Npoints, output_dim, n_params) -> (..., output_dim, n_params)

        # Transpose the transformed points if requested
        if transpose:
            transformed_points = numpy.moveaxis(
                transformed_points, -1, 0
            )  # (..., output_dim) -> (output_dim, ...)
            jacobian_dx = (
                numpy.moveaxis(jacobian_dx, -2, 0) if jacobian_dx is not None else None
            )  # (..., output_dim, input_dim) -> (output_dim, ..., input_dim)
            jacobian_dp = (
                numpy.moveaxis(jacobian_dp, -2, 0) if jacobian_dp is not None else None
            )  # (..., output_dim, n_params) -> (output_dim, ..., n_params)

        # Return the result as a TransformResult object
        return self._return_transform_result(
            self.result_class(
                transformed_points=transformed_points,
                jacobian_dx=jacobian_dx,
                jacobian_dp=jacobian_dp,
                transpose=transpose,
            )
        )

    def inverse_transform(
        self,
        points: ArrayLike,
        *,
        transpose: bool = False,
        dx: bool = False,
        dp: bool = False,
        **kwargs,
    ) -> TransformResult:
        r"""
        Apply the inverse transformation to the given points, mapping output space back to input space.

        The input points are assumed to have shape ``(..., output_dim)`` or ``(output_dim, ...)``,
        depending on the ``transpose`` flag.

        The output points will have shape ``(..., input_dim)`` if ``transpose=False``,
        or ``(input_dim, ...)`` if ``transpose=True``.

        .. note::

            The input ``points`` are automatically converted to a NumPy array of type ``float64``.


        Parameters
        ----------
        points : ArrayLike
            Input points to be inverse-transformed. Shape ``(..., output_dim)``
            or ``(output_dim, ...)`` if ``transpose=True``.

        transpose : bool, optional
            If True, the input points are transposed to shape ``(output_dim, ...)``. Default is False.

        dx : bool, optional
            If True, compute the Jacobian with respect to the input points. Default is False.

        dp : bool, optional
            If True, compute the Jacobian with respect to the parameters. Default is False.

        **kwargs
            Additional arguments passed to the underlying ``_inverse_transform`` method.


        Returns
        -------
        :class:`TransformResult`
            Contains the inverse-transformed points and the Jacobian matrices (if requested).


        Jacobians
        ---------
        Two Jacobian matrices can optionally be computed:

        - ``dx``: Jacobian of the inverse-transformed points with respect to the input points.
          Shape: ``(..., input_dim, output_dim)``
          Example:

            .. code-block:: python

                jacobian_dx[..., 0, 0]  # ∂X_i/∂X_o
                jacobian_dx[..., 0, 1]  # ∂X_i/∂Y_o
                jacobian_dx[..., 1, 0]  # ∂Y_i/∂X_o
                jacobian_dx[..., 1, 1]  # ∂Y_i/∂Y_o

        - ``dp``: Jacobian of the inverse-transformed points with respect to the transformation parameters.
          Shape: ``(..., input_dim, n_params)``
          Example:

            .. code-block:: python

                jacobian_dp[..., 0, 0]  # ∂X_i/∂λ_1
                jacobian_dp[..., 0, 1]  # ∂X_i/∂λ_2
                jacobian_dp[..., 1, 0]  # ∂Y_i/∂λ_1
                jacobian_dp[..., 1, 1]  # ∂Y_i/∂λ_2

        The Jacobians are only computed if ``dx`` or ``dp`` are True.


        Developer Notes
        ----------------
        Subclasses must implement the ``_inverse_transform`` method. This method should:

        1. Accept a NumPy array of shape ``(n_points, output_dim)``.
        2. Return three arrays:

            - ``transformed_points``: shape ``(n_points, input_dim)``.
            - ``jacobian_dx``: shape ``(n_points, input_dim, output_dim)`` if ``dx=True``, else None.
            - ``jacobian_dp``: shape ``(n_points, input_dim, n_params)`` if ``dp=True``, else None.

        """
        # Check the boolean flags
        if not isinstance(dx, bool):
            raise TypeError(f"dx must be a boolean, got {type(dx)}")
        if not isinstance(dp, bool):
            raise TypeError(f"dp must be a boolean, got {type(dp)}")
        if not isinstance(transpose, bool):
            raise TypeError(f"transpose must be a boolean, got {type(transpose)}")

        # Check if the transformation is set
        if not self.is_set():
            raise ValueError(
                "Transformation parameters are not set. Please set the parameters before transforming points."
            )

        # Convert input points to float
        points = numpy.asarray(points, dtype=numpy.float64)

        # Check the shape of the input points
        if points.ndim < 2:
            raise ValueError(
                f"Input points must have at least 2 dimensions, got {points.ndim} dimensions."
            )

        # Transpose the input points if requested
        if transpose:
            points = numpy.moveaxis(
                points, 0, -1
            )  # (output_dim, ...) -> (..., output_dim)

        # Save the shape of the input points
        shape = points.shape  # (..., output_dim)

        # Check the last dimension of the input points
        if shape[-1] != self.output_dim:
            raise ValueError(
                f"Input points must have {self.output_dim} dimensions, got {shape[-1]} dimensions."
            )

        # Flatten the input points to 2D for processing
        points = points.reshape(-1, self.output_dim)  # (Npoints, output_dim)

        # Apply the inverse transformation
        transformed_points, jacobian_dx, jacobian_dp = self._inverse_transform(
            points, dx=dx, dp=dp, **kwargs
        )  # (Npoints, input_dim), (Npoints, input_dim, output_dim), (Npoints, input_dim, Nparams)

        # Reshape the transformed points to the original shape
        transformed_points = transformed_points.reshape(
            *shape[:-1], self.input_dim
        )  # (Npoints, input_dim) -> (..., input_dim)
        jacobian_dx = (
            jacobian_dx.reshape(*shape[:-1], self.input_dim, self.output_dim)
            if jacobian_dx is not None
            else None
        )  # (..., input_dim, output_dim)
        jacobian_dp = (
            jacobian_dp.reshape(*shape[:-1], self.input_dim, self.n_params)
            if jacobian_dp is not None
            else None
        )  # (..., input_dim, n_params)

        # Transpose the transformed points if requested
        if transpose:
            transformed_points = numpy.moveaxis(
                transformed_points, -1, 0
            )  # (..., input_dim) -> (input_dim, ...)
            jacobian_dx = (
                numpy.moveaxis(jacobian_dx, -2, 0) if jacobian_dx is not None else None
            )  # (..., input_dim, output_dim) -> (input_dim, ..., output_dim)
            jacobian_dp = (
                numpy.moveaxis(jacobian_dp, -2, 0) if jacobian_dp is not None else None
            )  # (..., input_dim, n_params) -> (input_dim, ..., n_params)

        # Return the result as a InverseTransformResult object
        return self._return_inverse_transform_result(
            self.inverse_result_class(
                transformed_points=transformed_points,
                jacobian_dx=jacobian_dx,
                jacobian_dp=jacobian_dp,
                transpose=transpose,
            )
        )

    # =============================================
    # I/O Methods
    # =============================================
    def to_dict(self) -> Dict[str, Any]:
        r"""
        Serialize the transformation to a dictionary.

        Here is an example of the dictionary structure:

        .. code-block:: python

            from pycvcam import Cv2Distortion
            from pycvcam import write_transform

            distortion = Cv2Distortion(...)
            distortion.parameters = numpy.array([0.1, 0.2, 0.3, 0.01, 0.5])
            disto_dict = distortion.to_dict()

        The content of the dict will be similar to:

        .. code-block:: json

            {
                "type": "Cv2Distortion",
                "version": "1.3.0",
                "date": "2023-01-01T00:00:00",
                "parameters": [0.1, 0.2, 0.3, 0.01, 0.5],
                "constants": null
            }

        .. seealso::

            - :meth:`from_dict` : Method to create a Transform object from a dictionary.
            - :meth:`to_json` : Method to write the Transform object to a JSON file.

        Returns
        -------
        Dict[str, Any]
            A dictionary representation of the transformation.

        """
        # If not set, raise an error
        if not self.is_set():
            raise ValueError(
                "Transformation parameters are not set. Please set the parameters before serializing to a dictionary."
            )

        # Create a dict containing the Transform object's data
        transform_data = {}
        transform_data["type"] = type(self).__name__
        transform_data["version"] = __version__
        transform_data["date"] = datetime.datetime.now().isoformat()
        transform_data["parameters"] = (
            list(self.parameters) if self.parameters is not None else None
        )
        transform_data["constants"] = (
            list(self.constants) if self.constants is not None else None
        )

        return transform_data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Transform:
        r"""
        Create a Transform object from a dictionary.

        The input dictionary should have the following structure:

        .. code-block:: json

            {
                "type": "Cv2Distortion",
                "version": "1.3.0",
                "date": "2023-01-01T00:00:00",
                "parameters": [0.1, 0.2, 0.3, 0.01, 0.5],
                "constants": null
            }

        .. seealso::

            - :meth:`to_dict` : Method to serialize the Transform object to a dictionary.
            - :meth:`from_json` : Method to read a Transform object from a JSON file.

        Parameters
        ----------
        data : Dict[str, Any]
            A dictionary representation of the transformation.

        Returns
        -------
        :class:`Transform`
            A Transform object created from the input dictionary.

        Raises
        -------
        ValueError
            If the input dictionary does not contain the required keys or has invalid values.
        """
        if not isinstance(data, dict):
            raise TypeError(f"data must be a dictionary, got {type(data)}")

        if not "parameters" in data:
            raise ValueError("Missing 'parameters' key in transform data.")

        if not "constants" in data:
            raise ValueError("Missing 'constants' key in transform data.")

        if not "type" in data:
            print(
                "[pycvcam] Missing 'type' key in transform data. Loading without type verification."
            )

        if "type" in data and not data["type"] == cls.__name__:
            raise ValueError(
                f"Transform type mismatch, expected {cls.__name__} but got {data['type']}"
            )

        # Create an instance of the Transform subclass
        transform = cls(
            parameters=data.get("parameters", None),
            constants=data.get("constants", None),
        )

        return transform

    def to_json(self, filepath: str) -> None:
        r"""
        Write the transformation to a JSON file.

        .. code-block:: python

            from pycvcam import Cv2Distortion
            from pycvcam import write_transform

            distortion = Cv2Distortion(...)
            distortion.parameters = numpy.array([0.1, 0.2, 0.3, 0.01, 0.5])
            distortion.to_json("distortion.json")

        The content of the JSON file will be similar to:

        .. code-block:: json

            {
                "type": "Cv2Distortion",
                "version": "1.3.0",
                "date": "2023-01-01T00:00:00",
                "parameters": [0.1, 0.2, 0.3, 0.01, 0.5],
                "constants": null
            }

        .. seealso::

            - :meth:`from_dict` : Method to create a Transform object from a dictionary.
            - :meth:`from_json` : Method to read a Transform object from a JSON file.

        Parameters
        ----------
        filepath : str
            The path to the JSON file where the transformation will be saved.

        """
        transform_data = self.to_dict()

        # Write the transform data to a JSON file
        with open(filepath, "w") as json_file:
            json.dump(transform_data, json_file, indent=4)

    @classmethod
    def from_json(cls, filepath: str) -> Transform:
        r"""
        Read a Transform object from a JSON file.

        The input JSON file should have the following structure:

        .. code-block:: json

            {
                "type": "Cv2Distortion",
                "version": "1.3.0",
                "date": "2023-01-01T00:00:00",
                "parameters": [0.1, 0.2, 0.3, 0.01, 0.5],
                "constants": null
            }

        .. seealso::

            - :meth:`to_dict` : Method to serialize the Transform object to a dictionary.
            - :meth:`to_json` : Method to write the Transform object to a JSON file.

        Parameters
        ----------
        filepath : str
            The path to the JSON file containing the transformation data.

        Returns
        -------
        :class:`Transform`
            A Transform object created from the input JSON file.

        Raises
        -------
        ValueError
            If the JSON file does not contain the required keys or has invalid values.
        """
        # Read the transform data from the JSON file
        with open(filepath, "r") as json_file:
            transform_data = json.load(json_file)

        return cls.from_dict(transform_data)
