.. currentmodule:: pycvcam

ABC Transform
========================

.. contents:: Table of Contents
   :local:
   :depth: 2
   :backlinks: top


Transform Class
---------------------

.. autoclass:: Transform
   :no-members:

Public Methods of Transform subclasses
----------------------------------------------

Transformation caracteristics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To have informations on the transformation caracteristics, use the following methods:

.. autosummary::
   :toctree: ../_autosummary/

   Transform.input_dim
   Transform.output_dim
   Transform.parameters
   Transform.n_params
   Transform.parameter_names
   Transform.constants
   Transform.n_constants
   Transform.constant_names
   Transform.__repr__
    

Transforming Points
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To transform points using the transformation from :math:`\mathbb{R}^{\text{input dim}}` to :math:`\mathbb{R}^{\text{output dim}}`, use the following method:

.. autosummary::
   :toctree: ../_autosummary/

   Transform.transform
   Transform.inverse_transform


Save and Load Transformations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To save and load transformations, use the following methods:

.. autosummary::
   :toctree: ../_autosummary/

   Transform.copy
   Transform.to_dict
   Transform.from_dict
   Transform.to_json
   Transform.from_json

