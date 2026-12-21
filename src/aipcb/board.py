"""Board description handed to the KiCad worker."""
from __future__ import annotations

from pydantic import BaseModel


class Place(BaseModel):
    x: float
    y: float
    rot: float = 0


class Track(BaseModel):
    """A critical connection laid before autorouting and locked."""
    net: str
    points: list[tuple[float, float]]
    width: float
    layer: str = "F.Cu"


class BoardSpec(BaseModel):
    width: float
    height: float
    places: dict[str, Place]
    pour_net: str | None = "GND"
    locked_tracks: list[Track] = []
