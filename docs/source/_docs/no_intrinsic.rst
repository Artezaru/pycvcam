.. currentmodule:: pycvcam

NoIntrinsic Class
===================

.. contents:: Table of Contents
   :local:
   :depth: 2
   :backlinks: top

Overview
--------

.. autoclass:: NoIntrinsic
   :no-members:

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

   NoIntrinsic._transform
   NoIntrinsic._inverse_transform
