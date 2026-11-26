.. currentmodule:: pycvcam

NoDistortion Class
===================

.. contents:: Table of Contents
   :local:
   :depth: 2
   :backlinks: top

Overview
--------

.. autoclass:: NoDistortion
   :no-members:

Performing Projections
----------------------

Use the ``transform`` and ``inverse_transform`` methods from
:class:`pycvcam.core.Transform` to perform distortion projections:

- ``transform``: maps ``normalized_points`` → ``distorted_points``.
- ``inverse_transform``: maps ``distorted_points`` → ``normalized_points``.

Jacobians with respect to the input points and distortion parameters
can be computed by enabling the ``dx`` and ``dp`` flags:

- ``dx=True``: compute ∂distorted_points / ∂normalized_points
- ``dp=True``: compute ∂distorted_points / ∂distortion_parameters

.. autosummary::
   :toctree: ../_autosummary/

   NoDistortion._transform
   NoDistortion._inverse_transform
