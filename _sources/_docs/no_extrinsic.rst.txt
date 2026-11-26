.. currentmodule:: pycvcam

NoExtrinsic Class
===================

.. contents:: Table of Contents
   :local:
   :depth: 2
   :backlinks: top

Overview
--------

.. autoclass:: NoExtrinsic
   :no-members:

Performing Projections
----------------------

Use the ``transform`` and ``inverse_transform`` methods from
:class:`pycvcam.Transform` to perform extrinsic projections:

- ``transform``: maps ``world_points`` → ``normalized_points``.
- ``inverse_transform``: maps ``normalized_points`` → ``world_points``.

Jacobians with respect to the input points and extrinsic parameters
can be computed by enabling the ``dx`` and ``dp`` flags:

- ``dx=True``: compute ∂normalized_points / ∂world_points
- ``dp=True``: compute ∂normalized_points / ∂extrinsic_parameters

.. autosummary::
   :toctree: ../_autosummary/

   NoExtrinsic._transform
   NoExtrinsic._inverse_transform
