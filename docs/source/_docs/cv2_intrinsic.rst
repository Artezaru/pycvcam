.. currentmodule:: pycvcam

Cv2Intrinsic Class
==================

.. contents:: Table of Contents
   :local:
   :depth: 2
   :backlinks: top
   
Overview
--------

.. autoclass:: Cv2Intrinsic
   :no-members:

Instantiation
-------------

The :class:`pycvcam.Cv2Intrinsic` class can be instantiated in two ways:

- **From a 3×3 intrinsic matrix** using the classmethod :meth:`from_matrix`.
- **From a parameter vector** using the classmethod :meth:`from_vector`.

.. autosummary::
   :toctree: ../_autosummary/

   Cv2Intrinsic.from_matrix
   Cv2Intrinsic.from_vector

Accessing Parameters
--------------------

The intrinsic parameters and constants can be accessed via the base class
:class:`pycvcam.core.Transform`:

- ``parameters``: returns a vector of intrinsic parameters `[f_x, f_y, c_x, c_y]`.
- ``constants``: returns any constants (none for Cv2Intrinsic).

Convenience properties are provided for direct access:

.. autosummary::
   :toctree: ../_autosummary/

   Cv2Intrinsic.focal_length_x
   Cv2Intrinsic.focal_length_y
   Cv2Intrinsic.principal_point_x
   Cv2Intrinsic.principal_point_y
   Cv2Intrinsic.intrinsic_matrix
   Cv2Intrinsic.intrinsic_vector

Performing Projections
----------------------

Use the ``transform`` and ``inverse_transform`` methods from
:class:`pycvcam.core.Transform` to perform intrinsic projections:

- ``transform``: maps ``distorted_points`` → ``image_points``.
- ``inverse_transform``: maps ``image_points`` → ``distorted_points``.

Jacobians with respect to the input points and intrinsic parameters
can be computed by enabling the ``dx`` and ``dp`` flags:

- ``dx=True``: compute ∂image_points / ∂distorted_points
- ``dp=True``: compute ∂image_points / ∂intrinsic_parameters

.. autosummary::
   :toctree: ../_autosummary/

   Cv2Intrinsic._transform
   Cv2Intrinsic._inverse_transform

Examples
--------

Create an intrinsic object from a matrix:

.. code-block:: python

   import numpy
   from pycvcam import Cv2Intrinsic

   intrinsic_matrix = numpy.array([[1000, 0, 320],
                                   [0, 1000, 240],
                                   [0,    0,   1]])
   intrinsic = Cv2Intrinsic.from_matrix(intrinsic_matrix)

Transform distorted points to image points:

.. code-block:: python

   distorted_points = numpy.array([[100, 200],
                                   [150, 250],
                                   [200, 300]])

   # Forward projection
   result = intrinsic.transform(distorted_points)
   image_points = result.image_points
   print("Image points:\n", image_points)

Compute Jacobians:

.. code-block:: python

   result = intrinsic.transform(distorted_points, dx=True, dp=True)
   jacobian_dx = result.jacobian_dx
   jacobian_dp = result.jacobian_dp
   print("Jacobian w.r.t input points:\n", jacobian_dx)
   print("Jacobian w.r.t intrinsic parameters:\n", jacobian_dp)

Inverse transformation:

.. code-block:: python

   inverse_result = intrinsic.inverse_transform(image_points, dx=True, dp=True)
   recovered_distorted = inverse_result.distorted_points
   print("Recovered distorted points:\n", recovered_distorted)