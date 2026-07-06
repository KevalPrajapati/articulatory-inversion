"""mouthgen — audio -> articulatory-EMA -> talking midsagittal-mouth GIF.

Three composable stages:
    inversion.invert(audio)        -> (ema, fps)
    postprocess.ema_to_poses(ema)  -> poses
    render.render(poses, fps, out) -> gif
or all at once: pipeline.generate(audio, out_gif).
"""
from .inversion import invert
from .postprocess import ema_to_poses
from .render import render
from .pipeline import generate

__all__ = ["invert", "ema_to_poses", "render", "generate"]
