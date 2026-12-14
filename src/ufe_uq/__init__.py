"""ufe_uq: thin adapter exposing ufe as a uqkit model (only place importing both)."""

from ufe_uq.fields import field_weights, node_coordinates
from ufe_uq.model import CylinderModel, params_to_config

__all__ = ["CylinderModel", "params_to_config", "field_weights", "node_coordinates"]
