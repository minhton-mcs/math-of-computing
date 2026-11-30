"""AMSGrad draft; complete and register it in this file."""

from optimizer_arena.optimizers._template import OptimizerTemplate


class AMSGrad(OptimizerTemplate):
    name = "amsgrad"
