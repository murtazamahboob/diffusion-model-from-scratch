"""Diffusion Model from Scratch — DDPM in pure NumPy."""

from .diffusion import DDPM
from .model import Denoiser
from .schedules import Schedule, cosine_schedule, linear_schedule

__version__ = "1.0.0"
__all__ = ["DDPM", "Denoiser", "Schedule", "cosine_schedule",
           "linear_schedule"]
