from typing import Tuple


def calculate_flops(model=None, input_shape=None, **kwargs) -> Tuple[int, int, int]:
    """Fallback calflops implementation.

    Returns zeros so training can proceed even without the real dependency.
    """
    return 0, 0, 0
