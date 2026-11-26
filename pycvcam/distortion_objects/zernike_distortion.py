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
from typing import Optional, Tuple, List, ClassVar
from numpy.typing import ArrayLike
import numpy
from numbers import Real, Integral
import pyzernike

from ..core.distortion import Distortion
from ..optimize.optimize_input_points import optimize_input_points_gn


class ZernikeDistortion(Distortion):
    r"""
    Subclass of the :class:`pycvcam.Distortion` class that represents a Zernike
    decomposition distortion model.

    .. note::

        This class represents the distortion transformation, which is the middle step of
        the process from the ``world_points`` to the ``image_points``.

    The ``ZernikeDistortion`` model consists of a Zernike polynomial decomposition of
    the distortion along the x and y axes. The distortion is represented as a sum of
    Zernike polynomials, which are orthogonal polynomials defined on the unit disk.

    Lets consider ``normalized_points`` in the camera normalized coordinate system
    :math:`\vec{x}_n = (x_n, y_n)`, the corresponding ``distorted_points`` in
    the camera normalized coordinate system are given :math:`\vec{x}_d` can be obtained by :

    .. math::

        x_{d} = x_{n} + \sum_{n=0}^{N_{zer}} \sum_{m=-n}^{n} C^{x}_{n,m} Z_{nm}(\rho, \theta)

    .. math::

        y_{d} = y_{n} + \sum_{n=0}^{N_{zer}} \sum_{m=-n}^{n} C^{y}_{n,m} Z_{nm}(\rho, \theta)

    where :math:`Z_{nm}(\rho, \theta)` are the Zernike polynomials, :math:`C^{x}_{n,m}`
    and :math:`C^{y}_{n,m}` are the Zernike coefficients for the x and y coordinates,
    respectively, and :math:`\rho` and :math:`\theta` are the polar coordinates of the
    normalized points in the defined unit ellipse with
    radius :math:`R_x, R_y` and center :math:`(x_0, y_0)`:

    .. math::

        \rho = \sqrt{\left(\frac{x_{n} - x_{0}}{R_x}\right)^2 + \left(\frac{y_{n} - y_{0}}{R_y}\right)^2}

    .. math::

        \theta = \arctan2(y_{n} - y_{0}, x_{n} - x_{0})

    .. note::

        For more informations about Zernike polynomials, see the package pyzernike (https://github.com/Artezaru/pyzernike).

    This transformation is caracterized by n_params parameters and 4 constants:

    - n_params parameters :math:`C^{x}_{n,m}` and :math:`C^{y}_{n,m}` for the Zernike coefficients.
    - 4 constants :math:`(R_x, R_y, x_0, y_0)` for the radius and center of the ellipse
      of definition of the Zernike polynomials.

    Only coefficients for :math:`n \leq N_{zer}` and :math:`m \in [-n, n]` and
    :math:`n-m \equiv 0 \mod 2` are stored.

    The coefficients are storred in a ``parameters`` 1D-array with the OSA/ANSI
    standard indices but with a x/y separation:

    - C^{x}_{0,0}, parameters[0] for the x coordinate :math:`n=0, m=0`
    - C^{y}_{0,0}, parameters[1] for the y coordinate :math:`n=0, m=0`
    - C^{x}_{1,-1}, parameters[2] for the x coordinate :math:`n=1, m=-1`
    - C^{y}_{1,-1}, parameters[3] for the y coordinate :math:`n=1, m=-1`
    - C^{x}_{1,1}, parameters[4] for the x coordinate :math:`n=1, m=1`
    - C^{y}_{1,1}, parameters[5] for the y coordinate :math:`n=1, m=1`
    - C^{x}_{2,-2}, parameters[6] for the x coordinate :math:`n=2, m=-2`
    - C^{y}_{2,-2}, parameters[7] for the y coordinate :math:`n=2, m=-2`
    - C^{x}_{2,0}, parameters[8] for the x coordinate :math:`n=2, m=0`
    - C^{y}_{2,0}, parameters[9] for the y coordinate :math:`n=2, m=0`
    - C^{x}_{2,2}, parameters[10] for the x coordinate :math:`n=2, m=2`
    - C^{y}_{2,2}, parameters[11] for the y coordinate :math:`n=2, m=2`
    - ...

    The number of parameters is given by the formula:

    .. math::

        N_{params} = (N_{zer}+1)(N_{zer}+2)

    +----------------------------+---------------------------------+-------------------------------------+
    | Ordre of Zernike ``n_zer`` | Nparameters for X or Y          | Nparameters in model ``n_params``   |
    +============================+=================================+=====================================+
    | None                       | 0                               | 0                                   |
    +----------------------------+---------------------------------+-------------------------------------+
    | 0                          | 1                               | 2                                   |
    +----------------------------+---------------------------------+-------------------------------------+
    | 1                          | 3                               | 6                                   |
    +----------------------------+---------------------------------+-------------------------------------+
    | 2                          | 6                               | 12                                  |
    +----------------------------+---------------------------------+-------------------------------------+
    | 3                          | 10                              | 20                                  |
    +----------------------------+---------------------------------+-------------------------------------+
    | 4                          | 15                              | 30                                  |
    +----------------------------+---------------------------------+-------------------------------------+

    To compute the Distortion, the user must define the unit circle in which the normalized points are defined.
    The unit circle is defined by the radius :math:`R` and the center :math:`(x_{0}, y_{0})`.

    .. important::

        To update the number of parameters after initialization, set the ``n_params`` or ``n_zer`` property.
        The internal parameters array will be set to ``None`` after changing the number of parameters,
        and must be re-initialized with the new number of parameters before use.

        During instantiation:

        - If both ``parameters`` and (``n_params`` or ``n_zer``) are provided, the length of
          ``parameters`` must match ``n_params`` (see table above).
        - If only ``n_params`` or ``n_zer`` is provided, the parameters array will be None and must
          be set before use.
        - If only ``parameters`` is provided, the number of parameters is
          inferred from the length of the array.
        - If neither is provided, ``n_params`` defaults to 0
          and the parameters array is None.


    Parameters
    ----------
    parameters : Optional[ArrayLike], optional
        Distortion parameters of shape ``(n_params,)`` ordered according to
        the selected OpenCV model.

        If ``None`` (default), the parameters can be set later.

    constants : Optional[ArrayLike], optional
        Distortion constants of shape ``(4,)`` containing the radius and center
        of the ellipse of definition of the Zernike polynomials
        in the order: (R_x, R_y, x_0, y_0). If ``None`` (default),
        the constants are set to (1.0, 1.0, 0.0, 0.0) by default.

    n_params : Optional[int], optional
        Number of parameters of the distortion model. If not specified,
        it is inferred from the length of ``parameters``. The given number of parameters
        must match a valid number of parameters for the Zernike distortion model,
        which is in [0, 2, 6, 12, 20, 30, ...] and given by the formula
        :math:`N_{params} = (N_{zer}+1)(N_{zer}+2)`, where :math:`N_{zer}`
        is the order of the Zernike polynomials.

    n_zer : Optional[int], optional
        Order of the Zernike polynomials. If not specified, it is inferred
        from the length of ``parameters``.

    """

    _n_constants: ClassVar[int] = 4

    def __init__(
        self,
        parameters: Optional[ArrayLike] = None,
        constants: Optional[ArrayLike] = None,
        n_params: Optional[Integral] = None,
        n_zer: Optional[int] = None,
    ) -> None:
        self._parameters = None
        self._n_params = None

        if n_params is not None and n_zer is not None:
            if not isinstance(n_params, Integral) or not isinstance(n_zer, Integral):
                raise TypeError("n_params and n_zer should be integers.")
            if n_params < 0 or n_zer < 0:
                raise ValueError("n_params and n_zer should be non-negative integers.")
            if not n_params == (n_zer + 1) * (n_zer + 2):
                raise ValueError("n_params and n_zer should be consistent.")

        if n_zer is not None:
            if not isinstance(n_zer, Integral):
                raise TypeError("n_zer should be an integer.")
            if n_zer < 0:
                raise ValueError("n_zer should be a non-negative integer.")
            n_params = (n_zer + 1) * (n_zer + 2)

        if parameters is None and n_params is None:
            self.n_params = 0
        elif parameters is not None and n_params is None:
            parameters = numpy.asarray(parameters, dtype=numpy.float64)
            if parameters.ndim != 1:
                raise ValueError("Parameters should be a 1D array.")
            self.n_params = parameters.size
        elif parameters is None and n_params is not None:
            self.n_params = n_params
        else:
            self.n_params = n_params

        if constants is None:
            constants = numpy.array([1.0, 1.0, 0.0, 0.0], dtype=numpy.float64)

        # Initialize the Transform base class
        super().__init__(parameters=parameters, constants=constants)

    def copy(self) -> ZernikeDistortion:
        r"""
        Return a deep copy of the transformation with the same parameters and constants.

        Returns
        -------
        ZernikeDistortion
            A deep copy of the transformation,  with the same parameters and constants.

        """
        parameters = self.parameters.copy() if self.parameters is not None else None
        constants = self.constants.copy() if self.constants is not None else None
        n_params = self.n_params
        return self.__class__(
            parameters=parameters, constants=constants, n_params=n_params
        )

    # =============================================
    # Overwrite some properties from the base class
    # =============================================
    @property
    def n_constants(self):
        return self._n_constants

    @property
    def constants(self) -> numpy.ndarray:
        r"""
        [Get/Set] the constants of the distortion model.

        The constants are a numpy array of shape (4,) containing the radius and
        center of the ellipse of definition of the Zernike polynomials
        in the order: (R_x, R_y, x_0, y_0).


        Parameters
        ----------
        value : Optional[ArrayLike]
            The constants of the distortion model.
            Must be a 1D numpy array of shape (4,).
            If ``None``, the constants are set to (1.0, 1.0, 0.0, 0.0) by default.


        Returns
        -------
        numpy.ndarray
            The constants of the distortion model.
            An array of shape (4,) containing the radius and center
            of the ellipse of definition of the Zernike polynomials
            in the order: (R_x, R_y, x_0, y_0).
        """
        return self._constants

    @constants.setter
    def constants(self, value: Optional[ArrayLike]) -> None:
        if value is None:
            self._constants = numpy.array([1.0, 1.0, 0.0, 0.0], dtype=numpy.float64)
        else:
            value = numpy.asarray(value, dtype=numpy.float64)
            if value.ndim != 1 or value.size != 4:
                raise ValueError(
                    "The constants should be a 1D numpy array of shape (4,)."
                )
            if not numpy.isfinite(value).all():
                raise ValueError("The constants should be finite values.")
            if not numpy.all(value[:2] > 0):
                raise ValueError(
                    "The radius constants R_x and R_y should be positive values."
                )
            self._constants = value

    @property
    def n_params(self) -> int:
        r"""
        [Get/Set] the number of parameters of the distortion model.

        The given number of parameters must match a valid number of parameters for
        the Zernike distortion model, which is in [0, 2, 6, 12, 20, 30, ...] and given
        by the formula :math:`N_{params} = (N_{zer}+1)(N_{zer}+2)`,
        where :math:`N_{zer}` is the order of the Zernike polynomials.

        .. important::

            Setting this property will reset the parameters array to ``None``.

        Returns
        -------
        int
            The number of parameters of the distortion model.
        """
        return self._n_params

    @n_params.setter
    def n_params(self, value: Integral) -> None:
        if not isinstance(value, Integral):
            raise TypeError("The number of parameters should be an integer.")
        if value < 0:
            raise ValueError(
                "The number of parameters should be a non-negative integer."
            )
        value = int(value)

        if value == 0:
            self._n_params = 0
            self.parameters = None
            return

        n_zer = 0
        while (n_zer + 1) * (n_zer + 2) < value:
            n_zer += 1

        # Check if the number of parameters is valid
        if (n_zer + 1) * (n_zer + 2) != value:
            raise ValueError(
                "The number of parameters should be in [0, 2, 6, 12, 20, 30, ...]."
            )

        self._n_params = value
        self.parameters = (
            None  # Reset parameters when changing the number of parameters
        )

    @property
    def n_zer(self) -> Optional[int]:
        r"""
        [Get/Set] the order of the Zernike polynomials.

        The given order must be in [0, 1, 2, 3, 4, ...].

        .. important::

            Setting this property will reset the parameters array to ``None``.

        Returns
        -------
        Optional[int]
            The order of the Zernike polynomials.
            Or ``None`` if the number of parameters is 0.
        """
        n_params = self.n_params
        if n_params == 0:
            return None
        n_zer = 0
        while (n_zer + 1) * (n_zer + 2) < n_params:
            n_zer += 1
        return n_zer

    @n_zer.setter
    def n_zer(self, value: Optional[int]) -> None:
        if value is None:
            self.n_params = 0
            return
        if not isinstance(value, Integral):
            raise TypeError(
                "The order of the Zernike polynomials should be an integer."
            )
        if value < 0:
            raise ValueError(
                "The order of the Zernike polynomials should be a non-negative integer."
            )

        value = int(value)
        self.n_params = (value + 1) * (value + 2)

    @property
    def parameter_names(self) -> List[str]:
        r"""
        [Get] the names of the parameters of the distortion transformation : ["Cx(0, 0), Cy(0, 0), Cx(1, -1), Cy(1, -1), Cx(1, 1), Cy(1, 1), ...]

        Returns
        -------
        List[str]
            The names of the parameters of the distortion transformation.
        """
        return [
            val
            for pair in zip(self.parameter_x_names, self.parameter_y_names)
            for val in pair
        ]

    @property
    def parameter_x_names(self) -> List[str]:
        r"""
        [Get] the names of the parameters along the x-axis of the distortion transformation : ["Cx(0, 0), Cx(1, -1), Cx(1, 1), ...]

        Returns
        -------
        List[str]
            The names of the parameters of the distortion transformation.
        """
        if self.n_zer is None:
            return []
        return [
            f"Cx({n}, {m})"
            for n in range(self.n_zer + 1)
            for m in range(-n, n + 1)
            if (n + m) % 2 == 0
        ]

    @property
    def parameter_y_names(self) -> List[str]:
        r"""
        [Get] the names of the parameters along the y-axis of the distortion transformation : ["Cy(0, 0), Cy(1, -1), Cy(1, 1), ...]

        Returns
        -------
        List[str]
            The names of the parameters of the distortion transformation.
        """
        if self.n_zer is None:
            return []
        return [
            f"Cy({n}, {m})"
            for n in range(self.n_zer + 1)
            for m in range(-n, n + 1)
            if (n + m) % 2 == 0
        ]

    @property
    def constant_names(self) -> List[str]:
        r"""
        [Get] the names of the constants of the distortion transformation : ["R_x", "R_y", "x_0", "y_0"]

        Returns
        -------
        List[str]
            The names of the constants of the distortion transformation.
        """
        return ["R_x", "R_y", "x_0", "y_0"]

    # =================================================================
    # Radius and center of the unit disk
    # =================================================================
    @property
    def radius(self) -> float:
        r"""
        Get or set the radius of the unit circle in which the normalized points are defined.

        The value will be propagated to both `radius_x` and `radius_y`.
        The radius should be a positive number.

        Returns
        -------
        float
            The radius of the unit circle.
        """
        if abs(self.radius_x - self.radius_y) > 1e-6:
            raise ValueError(
                "The radius_x and radius_y should be the same for the unit circle. Please set the same value for both or use radius_x and radius_y separately for ellipses."
            )
        return self.radius_x

    @radius.setter
    def radius(self, value: Real) -> None:
        if not isinstance(value, Real):
            raise TypeError("The radius should be a float or an integer.")
        if value <= 0:
            raise ValueError("The radius should be a positive number.")
        self._constants[0] = float(value)
        self._constants[1] = float(value)  # Set radius_y to the same value as radius_x

    @property
    def radius_x(self) -> float:
        r"""
        Get or set the radius of the unit circle in the x direction.

        The radius should be a positive number.

        .. note::

           An alias for the radius of the unit circle in the x direction is ``rx``.

        Returns
        -------
        float
            The radius of the unit circle in the x direction.
        """
        return self._constants[0]

    @radius_x.setter
    def radius_x(self, value: Real) -> None:
        if not isinstance(value, Real):
            raise TypeError("The radius_x should be a float or an integer.")
        if value <= 0:
            raise ValueError("The radius_x should be a positive number.")
        self._constants[0] = float(value)

    @property
    def rx(self) -> float:
        return self.radius_x

    @rx.setter
    def rx(self, value: Real) -> None:
        self.radius_x = value

    @property
    def radius_y(self) -> float:
        r"""
        Get or set the radius of the unit circle in the y direction.

        The radius should be a positive number.

        .. note::

              An alias for the radius of the unit circle in the y direction is ``ry``.

        Returns
        -------
        float
            The radius of the unit circle in the y direction.
        """
        return self._constants[1]

    @radius_y.setter
    def radius_y(self, value: Real) -> None:
        if not isinstance(value, Real):
            raise TypeError("The radius_y should be a float or an integer.")
        if value <= 0:
            raise ValueError("The radius_y should be a positive number.")
        self._constants[1] = float(value)

    @property
    def ry(self) -> float:
        return self.radius_y

    @ry.setter
    def ry(self, value: Real) -> None:
        self.radius_y = value

    @property
    def center(self) -> numpy.ndarray:
        r"""
        Get or set the center of the unit circle in which the normalized points are defined.

        The center is a numpy array of shape (2,) containing the x and y coordinates of the center.

        Returns
        -------
        numpy.ndarray
            The center of the unit circle.
        """
        return self._constants[2:4]

    @center.setter
    def center(self, value: numpy.ndarray) -> None:
        value = numpy.asarray(value, dtype=numpy.float64)
        if value.ndim != 1 or value.size != 2:
            raise ValueError("The center should be a 1D numpy array of shape (2,).")
        if not numpy.isfinite(value).all():
            raise ValueError("The center should be finite values.")
        self._constants[2:4] = value

    @property
    def center_x(self) -> float:
        r"""
        Get or set the x coordinate of the center of the unit circle in which the normalized points are defined.

        The center_x should be a finite number.

        .. note::

            An alias for the x coordinate of the center of the unit circle is ``x0``.

        Returns
        -------
        float
            The x coordinate of the center of the unit circle.
        """
        return self._constants[2]

    @center_x.setter
    def center_x(self, value: Real) -> None:
        if not isinstance(value, Real):
            raise TypeError("The center_x should be a float or an integer.")
        if not numpy.isfinite(value):
            raise ValueError("The center_x should be a finite number.")
        self._constants[2] = float(value)

    @property
    def x0(self) -> float:
        return self.center_x

    @x0.setter
    def x0(self, value: Real) -> None:
        self.center_x = value

    @property
    def center_y(self) -> float:
        r"""
        Get or set the y coordinate of the center of the unit circle in which the normalized points are defined.

        The center_y should be a finite number.

        .. note::

            An alias for the y coordinate of the center of the unit circle is ``y0``.

        Returns
        -------
        float
            The y coordinate of the center of the unit circle.
        """
        return self._constants[3]

    @center_y.setter
    def center_y(self, value: Real) -> None:
        if not isinstance(value, Real):
            raise TypeError("The center_y should be a float or an integer.")
        if not numpy.isfinite(value):
            raise ValueError("The center_y should be a finite number.")
        self._constants[3] = float(value)

    @property
    def y0(self) -> float:
        return self.center_y

    @y0.setter
    def y0(self, value: Real) -> None:
        self.center_y = value

    def set_zero(self) -> None:
        r"""
        Set all the distortion parameters to zero.
        """
        if self.n_params > 0:
            self.parameters = numpy.zeros(self.n_params, dtype=numpy.float64)

    # =================================================================
    # Distortion Model Coefficients
    # =================================================================
    @property
    def parameters_x(self) -> Optional[numpy.ndarray]:
        r"""
        Get  or set the Zernike coefficients for the x coordinate.

        .. warning::

            The value must be a 1D numpy array with the same number of elements as the number of parameters requested by the model.
            Use ``parameters``, ``n_zer`` or ``n_params`` to change the model !

        Returns
        -------
        Optional[numpy.ndarray]
            The Zernike coefficients for the x coordinate. If no distortion is applied, returns None.
        """
        if self.parameters is None:
            return None
        return self.parameters[0::2]

    @parameters_x.setter
    def parameters_x(self, value: numpy.ndarray) -> None:
        if self.parameters is None:
            raise ValueError(
                "No distortion model is defined. Set the parameters first."
            )
        value = numpy.asarray(value, dtype=numpy.float64)
        if not value.ndim == 1:
            raise ValueError(
                "The Zernike coefficients for the x coordinate should be a 1D numpy array."
            )
        if not value.size == self.n_params // 2:
            raise ValueError(
                f"The number of Zernike coefficients for the x coordinate should be {self.n_params // 2}."
            )
        if not numpy.all(numpy.isfinite(value)):
            raise ValueError(
                "The Zernike coefficients for the x coordinate should be finite numbers."
            )
        self.parameters[0::2] = value

    @property
    def parameters_y(self) -> Optional[numpy.ndarray]:
        r"""
        Get or set the Zernike coefficients for the y coordinate.

        .. warning::

            The value must be a 1D numpy array with the same number of elements as the number of parameters requested by the model.
            Use ``parameters``, ``n_zer`` or ``n_params`` to change the model !

        Returns
        -------
        Optional[numpy.ndarray]
            The Zernike coefficients for the y coordinate. If no distortion is applied, returns None.
        """
        if self.parameters is None:
            return None
        return self.parameters[1::2]

    @parameters_y.setter
    def parameters_y(self, value: numpy.ndarray) -> None:
        if self.parameters is None:
            raise ValueError(
                "No distortion model is defined. Set the parameters first."
            )
        value = numpy.asarray(value, dtype=numpy.float64)
        if not value.ndim == 1:
            raise ValueError(
                "The Zernike coefficients for the y coordinate should be a 1D numpy array."
            )
        if not value.size == self.n_params // 2:
            raise ValueError(
                f"The number of Zernike coefficients for the y coordinate should be {self.n_params // 2}."
            )
        if not numpy.all(numpy.isfinite(value)):
            raise ValueError(
                "The Zernike coefficients for the y coordinate should be finite numbers."
            )
        self.parameters[1::2] = value

    def get_index(self, n: Integral, m: Integral, coord: str) -> int:
        r"""
        Get the index of the Zernike coefficient for the given order and azimuthal frequency.

        .. math::

            j = n(n+2) + m + (0 \text{ if } coord = 'x' \text{ else } 1)

        Parameters
        ----------
        n : int
            The order of the Zernike polynomial.
        m : int
            The azimuthal frequency of the Zernike polynomial.
        coord : str
            The coordinate ('x' or 'y') for which to get the index.

        Returns
        -------
        int
            The index of the Zernike coefficient in the parameters array.
        """
        if coord not in ["x", "y"]:
            raise ValueError("The coordinate should be 'x' or 'y'.")
        if not isinstance(n, Integral) or not isinstance(m, Integral):
            raise TypeError("The order and azimuthal frequency should be integers.")
        n = int(n)
        m = int(m)
        if n < 0 or abs(m) > n or (n - m) % 2 != 0:
            raise ValueError(
                "Invalid order or azimuthal frequency for Zernike polynomial."
            )

        index = n * (n + 2) + m
        if coord == "y":
            index += 1
        return index

    def set_Cx(self, n: Integral, m: Integral, value: Real) -> None:
        r"""
        Set the Zernike coefficient for the x coordinate.

        Parameters
        ----------
        n : int
            The order of the Zernike polynomial.
        m : int
            The azimuthal frequency of the Zernike polynomial.
        value : float
            The value of the Zernike coefficient.
        """
        index = self.get_index(n, m, "x")
        if self.parameters is None:
            raise ValueError(
                "No distortion model is defined. Set the parameters first."
            )
        if not isinstance(value, Real):
            raise TypeError("The Zernike coefficient should be a float or an integer.")
        if not numpy.isfinite(value):
            raise ValueError("The Zernike coefficient should be a finite number.")
        value = float(value)
        if index >= self.n_params:
            raise ValueError(
                f"The order n={n} and azimuthal frequency m={m} are not valid for the current model with n_zer={self.n_zer}."
            )
        self.parameters[index] = value

    def get_Cx(self, n: Integral, m: Integral) -> Optional[float]:
        r"""
        Get the Zernike coefficient for the x coordinate.

        Parameters
        ----------
        n : int
            The order of the Zernike polynomial.
        m : int
            The azimuthal frequency of the Zernike polynomial.

        Returns
        -------
        Optional[float]
            The value of the Zernike coefficient.
        """
        index = self.get_index(n, m, "x")
        if index >= self.n_params:
            raise ValueError(
                f"The order n={n} and azimuthal frequency m={m} are not valid for the current model with n_zer={self.n_zer}."
            )
        if self.parameters is None:
            return None
        return self.parameters[index]

    def set_Cy(self, n: Integral, m: Integral, value: Real) -> None:
        r"""
        Set the Zernike coefficient for the y coordinate.

        Parameters
        ----------
        n : int
            The order of the Zernike polynomial.
        m : int
            The azimuthal frequency of the Zernike polynomial.
        value : float
            The value of the Zernike coefficient.
        """
        index = self.get_index(n, m, "y")
        if self.parameters is None:
            raise ValueError(
                "No distortion model is defined. Set the parameters first."
            )
        if not isinstance(value, Real):
            raise TypeError("The Zernike coefficient should be a float or an integer.")
        if not numpy.isfinite(value):
            raise ValueError("The Zernike coefficient should be a finite number.")
        value = float(value)
        if index >= self.n_params:
            raise ValueError(
                f"The order n={n} and azimuthal frequency m={m} are not valid for the current model with n_zer={self.n_zer}."
            )
        self.parameters[index] = value

    def get_Cy(self, n: Integral, m: Integral) -> Optional[float]:
        r"""
        Get the Zernike coefficient for the y coordinate.

        Parameters
        ----------
        n : int
            The order of the Zernike polynomial.
        m : int
            The azimuthal frequency of the Zernike polynomial.

        Returns
        -------
        Optional[float]
            The value of the Zernike coefficient.
        """
        index = self.get_index(n, m, "y")
        if index >= self.n_params:
            raise ValueError(
                f"The order n={n} and azimuthal frequency m={m} are not valid for the current model with n_zer={self.n_zer}."
            )
        if self.parameters is None:
            return None
        return self.parameters[index]

    # =================================================================
    # Display the distortion model
    # =================================================================
    def __repr__(self) -> str:
        r"""
        Return a string representation of the distortion model.

        Returns
        -------
        str
            The string representation of the distortion model.
        """
        if self.parameters is None:
            return "ZernikeDistortion: No distortion model"

        n_zer = self.n_zer
        n_params = self.n_params
        parameters_str = f"ZernikeDistortion: {n_params} parameters (n_zer={n_zer})\n"
        for n in range(n_zer + 1):
            for m in range(-n, n + 1, 2):
                parameters_str += f"  Cx[n={n}, m={m}] = {self.parameters[self.get_index(n, m, 'x')]:.6f}\n"
                parameters_str += f"  Cy[n={n}, m={m}] = {self.parameters[self.get_index(n, m, 'y')]:.6f}\n"
        return parameters_str

    # =================================================================
    # Implementation of the transformation methods
    # =================================================================
    def _transform(
        self, normalized_points: numpy.ndarray, *, dx: bool = False, dp: bool = False
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Compute the transformation from the ``normalized_points`` to the ``distorted_points``.

        Lets consider ``normalized_points`` in the camera normalized coordinate system :math:`\vec{x}_n = (x_n, y_n)`, the corresponding ``distorted_points`` in the camera normalized coordinate system are given :math:`\vec{x}_d` can be obtained by :

        .. math::

            x_{d} = x_{n} + \sum_{n=0}^{N_{zer}} \sum_{m=-n}^{n} C^{x}_{n,m} Z_{nm}(\rho, \theta)

        .. math::

            y_{d} = y_{n} + \sum_{n=0}^{N_{zer}} \sum_{m=-n}^{n} C^{y}_{n,m} Z_{nm}(\rho, \theta)

        The jacobians with respect to the distortion parameters is an array with shape (n_points, 2, n_params), where the last dimension represents the parameters in the order of the class attributes (Cx[0,0], Cy[0,0], Cx[1,-1], Cy[1,-1], Cx[1,1], Cy[1,1], ...).
        The jacobian with respect to the normalized points is an array with shape (n_points, 2, 2).

        The derivative of the distorted points with respect to the normalized points is given by:

        .. math::

            \frac{\partial x_{d}}{\partial x_{n}} = 1 + \sum_{n=0}^{N_{zer}} \sum_{m=-n}^{n} C^{x}_{n,m} \frac{\partial Z_{nm}}{\partial x_{n}}

        .. math::

            \frac{\partial x_{d}}{\partial y_{n}} = \sum_{n=0}^{N_{zer}} \sum_{m=-n}^{n} C^{x}_{n,m} \frac{\partial Z_{nm}}{\partial y_{n}}

        Where:

        .. math::

            \frac{\partial Z_{nm}}{\partial x_{n}} = \frac{\partial Z_{nm}}{\partial \rho} \cdot \frac{\partial \rho}{\partial x_{n}} + \frac{\partial Z_{nm}}{\partial \theta} \cdot \frac{\partial \theta}{\partial x_{n}}

        .. math::

            \frac{\partial Z_{nm}}{\partial y_{n}} = \frac{\partial Z_{nm}}{\partial \rho} \cdot \frac{\partial \rho}{\partial y_{n}} + \frac{\partial Z_{nm}}{\partial \theta} \cdot \frac{\partial \theta}{\partial y_{n}}

        .. seealso::

            Package ``pyzernike`` (https://github.com/Artezaru/pyzernike) for the implementation of the Zernike polynomials and their derivatives.

        .. warning::

            This method is not intended to be used directly, but rather through the :meth:`pycvcam.Transform.transform` method.
            Please ensure, the shape of the input ``normalized_points`` is (n_points, 2) before calling this method.

        Parameters
        ----------
        normalized_points : numpy.ndarray
            The normalized points in camera normalized coordinates to be transformed. Shape (n_points, 2).

        dx : bool, optional
            If True, the jacobian with respect to the normalized points is computed. Default is False

        dp : bool, optional
            If True, the jacobian with respect to the distortion parameters is computed. Default is False

        opencv : bool, optional
            If True, the distortion transformation is achieved using the OpenCV function ``projectPoints``.
            If False, the distortion transformation is achieved using the internal method.
            Default is False.

        Returns
        -------
        distorted_points : numpy.ndarray
            The distorted points in camera normalized coordinates. Shape (n_points, 2).

        jacobian_dx : Optional[numpy.ndarray]
            The jacobian of the distorted points with respect to the normalized points. Shape (n_points, 2, 2) if dx is True, otherwise None.

        jacobian_dp : Optional[numpy.ndarray]
            The jacobian of the distorted points with respect to the distortion parameters. Shape (n_points, 2, n_params) if dp is True, otherwise None.
        """
        # Prepare the inputs data for distortion
        x_N = normalized_points[:, 0]  # shape (n_points,)
        y_N = normalized_points[:, 1]  # shape (n_points,)
        n_params = self.n_params

        # Prepare the output jacobian arrays
        if dx:
            jacobian_dx = numpy.tile(
                numpy.eye(2, dtype=numpy.float64), (x_N.size, 1, 1)
            )  # shape (n_points, 2, 2)
        else:
            jacobian_dx = None

        if dp:
            jacobian_dp = numpy.zeros((x_N.size, 2, n_params), dtype=numpy.float64)
        else:
            jacobian_dp = None

        # If no distortion model is defined, return the normalized points
        if self.parameters is None:
            return normalized_points.copy(), jacobian_dx, jacobian_dp

        # Initialize the distorted points
        x_D = x_N.copy()
        y_D = y_N.copy()

        # Construct the derivatives to compute the Jacobian
        if dx:
            list_dx = [0, 1, 0]
            list_dy = [0, 0, 1]
        else:
            list_dx = [0]
            list_dy = [0]

        # Construct the zernike polynomial values and their derivatives
        if self.n_zer is not None:
            zernike_results = pyzernike.xy_zernike_polynomial_up_to_order(
                x_N,
                y_N,
                order=self.n_zer,
                Rx=self.radius_x,
                Ry=self.radius_y,
                x0=self.center[0],
                y0=self.center[1],
                x_derivative=list_dx,
                y_derivative=list_dy,
                default=numpy.nan,
            )

            # Initialize the distorted points and jacobians
            for n in range(self.n_zer + 1):
                for m in range(-n, n + 1, 2):
                    zernike_index = pyzernike.zernike_order_to_index(n=[n], m=[m])[0]
                    # Get the Zernike polynomial value
                    Z_nm = zernike_results[0][zernike_index]

                    # Get the dérivatives of the Zernike polynomial if requested
                    if dx:
                        Z_nm_dx = zernike_results[1][zernike_index]
                        Z_nm_dy = zernike_results[2][zernike_index]

                    # Extract the coefficients for the x and y coordinates
                    index_x = self.get_index(n, m, "x")
                    Cx = self.parameters[index_x]
                    index_y = self.get_index(n, m, "y")
                    Cy = self.parameters[index_y]

                    # Update the distorted points
                    x_D += Cx * Z_nm
                    y_D += Cy * Z_nm

                    if dx:
                        # Compute the Jacobian with respect to the normalized points
                        jacobian_dx[:, 0, 0] += Cx * Z_nm_dx
                        jacobian_dx[:, 0, 1] += Cx * Z_nm_dy
                        jacobian_dx[:, 1, 0] += Cy * Z_nm_dx
                        jacobian_dx[:, 1, 1] += Cy * Z_nm_dy

                    if dp:
                        # Compute the Jacobian with respect to the distortion parameters
                        jacobian_dp[:, 0, index_x] = Z_nm
                        jacobian_dp[:, 1, index_y] = Z_nm

        # Convert the distorted points back to the original coordinates
        distorted_points = numpy.empty_like(normalized_points, dtype=numpy.float64)
        distorted_points[:, 0] = x_D
        distorted_points[:, 1] = y_D

        # Return the distorted points and the jacobians if requested
        return distorted_points, jacobian_dx, jacobian_dp

    def _inverse_transform(
        self,
        distorted_points: numpy.ndarray,
        *,
        dx: bool = False,
        dp: bool = False,
        **kwargs,
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Compute the inverse transformation from the ``distorted_points`` to the ``normalized_points``.

        Lets consider ``distorted_points`` in the camera normalized coordinate system :math:`\vec{x}_d = (x_d, y_d)`, the corresponding ``normalized_points`` in the camera normalized coordinate system are obtained by an ``iterative`` algorithm that finds the points :math:`\vec{x}_n`.

        .. seealso::

            - :func:`pycvcam.optimize_input_points_gn` for the implementation of the iterative algorithm to find the inverse distortion points.

        The initial guess is setted to :math:`\vec{x}_{n} = \vec{x}_{d} - U(\vec{x}_{d})``, where :math:`U(\vec{x}_{d})` is the distortion field applied to the distorted points.

        .. warning::

            This method is not intended to be used directly, but rather through the :meth:`pycvcam.Transform.transform` method.
            Please ensure, the shape of the input ``image_points`` is (n_points, 2) before calling this method.

            The jacobians with respect to the distortion parameters and the distorted points are always None, since it is an iterative algorithm.

        Parameters
        ----------
        distorted_points : numpy.ndarray
            The distorted points in camera normalized coordinates to be transformed. Shape (n_points, 2).

        dx : bool, optional
            If True, the jacobian with respect to the distorted points is computed. Default is False

        dp : bool, optional
            If True, the jacobian with respect to the distortion parameters is computed. Default is False

        **kwargs : dict, optional
            Additional keyword arguments to pass to the iterative algorithm. Not used in this implementation.

        Returns
        -------
        normalized_points : numpy.ndarray
            The normalized points in camera normalized coordinates, which are equal to the x and y components of the image points. Shape (n_points, 2).

        jacobian_dx : Optional[numpy.ndarray]
            Always None, since the jacobian with respect to the distorted points is not computed by an iterative algorithm.

        jacobian_dp : Optional[numpy.ndarray]
            Always None, since the jacobian with respect to the distortion parameters is not computed by an iterative algorithm.
        """
        if dx or dp:
            print(
                "\n[WARNING]: Undistortion with dx=True or dp=True. The jacobians cannot be computed with this method. They are always None.\n"
            )

        # check if ftol, xtol, gtol, eps in kwargs and set auto=True if none of them is present
        if not any(key in kwargs for key in ["ftol", "xtol", "gtol", "eps"]):
            kwargs["auto"] = True

        normalized_points = optimize_input_points_gn(
            self,
            distorted_points,
            guess=2 * distorted_points
            - self._transform(distorted_points, dx=False, dp=False)[0],
            **kwargs,
        )

        return normalized_points, None, None
