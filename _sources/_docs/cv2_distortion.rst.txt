.. currentmodule:: pycvcam

Cv2Distortion Class
===================

.. contents:: Table of Contents
   :local:
   :depth: 2
   :backlinks: top

Overview
--------

.. autoclass:: Cv2Distortion
   :no-members:


Accessing Parameters
--------------------

The distortion parameters and constants can be accessed via the base class
:class:`pycvcam.Transform`:

- ``parameters``: returns a vector of distortion coefficients `[k1, k2, k3, ..., tau_x, tau_y]`.
- ``constants``: returns any constants (empty for Cv2Distortion).

Convenience properties are provided for direct access:

.. autosummary::
   :toctree: ../_autosummary/

   Cv2Distortion.k1
   Cv2Distortion.k2
   Cv2Distortion.k3
   Cv2Distortion.k4
   Cv2Distortion.k5
   Cv2Distortion.k6
   Cv2Distortion.p1
   Cv2Distortion.p2
   Cv2Distortion.s1
   Cv2Distortion.s2
   Cv2Distortion.s3
   Cv2Distortion.s4
   Cv2Distortion.tau_x
   Cv2Distortion.tau_y
   Cv2Distortion.set_zero


Performing Distortion
---------------------

Use the ``transform`` and ``inverse_transform`` methods from
:class:`pycvcam.Transform` to perform distortion and undistortion:

- ``transform``: maps ``normalized_points`` → ``distorted_points``.
- ``inverse_transform``: maps ``distorted_points`` → ``normalized_points``.

Jacobian computation:

- ``dx=True``: compute ∂distorted_points / ∂normalized_points
- ``dp=True``: compute ∂distorted_points / ∂distortion_parameters

.. autosummary::
   :toctree: ../_autosummary/

   Cv2Distortion._transform
   Cv2Distortion._transform_opencv
   Cv2Distortion._inverse_transform
   Cv2Distortion._inverse_transform_opencv
   Cv2Distortion._compute_tilt_matrix


Examples
--------

Create a distortion object with a specific number of parameters:

.. code-block:: python

   import numpy
   from pycvcam import Cv2Distortion

   parameters = numpy.array([0.1, 0.01, 0.02, 0.03, 0.001])
   distortion = Cv2Distortion(parameters=parameters)

Transform normalized points to distorted points:

.. code-block:: python

   normalized_points = numpy.array([[0.1, 0.2],
                                    [0.3, 0.4],
                                    [0.5, 0.6]])

   result = distortion.transform(normalized_points)
   distorted_points = result.distorted_points
   print(distorted_points)

Compute Jacobians:

.. code-block:: python

   result = distortion.transform(normalized_points, dx=True, dp=True)
   distorted_points_dx = result.jacobian_dx
   distorted_points_dp = result.jacobian_dp
   print(distorted_points_dx)
   print(distorted_points_dp)

Inverse transformation:

.. code-block:: python

   inverse_result = distortion.inverse_transform(distorted_points, dx=True, dp=True)
   normalized_points = inverse_result.normalized_points
   print(normalized_points)

