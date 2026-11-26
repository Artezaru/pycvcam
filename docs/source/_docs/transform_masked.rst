.. currentmodule:: pycvcam

TransformMasked Class
========================================

.. contents:: Table of Contents
   :local:
   :depth: 2
   :backlinks: top

.. note::

    See the main :class:`pycvcam.Transform` documentation for more details on how to use transformations.

TransformMasked Class
---------------------------

.. autoclass:: TransformMasked


Accessing sub-Transform object
------------------------------------------
The following attributes and methods are available for accessing the individual Transform object that make up a TransformMasked

.. autosummary::
   :toctree: ../_autosummary/

   TransformMasked.get_transform


Modified methods of TransformMasked objects
--------------------------------------------------------------
The following methods are modified for TransformMasked objects to handle 
the composition of multiple transformations:

.. autosummary::
   :toctree: ../_autosummary/

   TransformMasked.copy
   TransformMasked.from_dict
   TransformMasked.to_dict
   TransformMasked.__repr__


Performing transformations with TransformMasked objects
--------------------------------------------------------------

.. autosummary::
   :toctree: ../_autosummary/

   TransformMasked._transform
   TransformMasked._inverse_transform