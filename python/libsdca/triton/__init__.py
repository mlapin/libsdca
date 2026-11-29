"""The CUDA kernels of libsdca in Triton: one module per loss family (as include/sdca/loss/),
shared device math and launch plans, and one launch layer per framework (launch_torch,
launch_jax). Importing this package imports neither framework."""

# The register-row kernels hold both distributions in one tile up to this capacity.
DISTILLATION_REGISTER_CLASSES = 4096


# The existing unrolled scalar family handles fewer than this many columns.
DISTILLATION_NARROW_CLASSES = 12
_DISTILLATION_SHORT_MIN_ROWS = 1


def short_distillation_rows(n: int, c: int, temperature: float) -> bool:
    # An out-of-range parameter requires the established float64-work path.
    normal_temperature = 2.0**-126 <= temperature <= 2.0**126
    return (
        normal_temperature
        and n >= _DISTILLATION_SHORT_MIN_ROWS
        and 0 < c < DISTILLATION_NARROW_CLASSES
    )
