[Documentation](../README.md) › [Python](../PYTHON.md) › Precision

# Precision

Every input is stored in a floating-point dtype, which the outputs keep. The `precision`
option selects the arithmetic.

| Input dtype | Stored as |
| --- | --- |
| `float32`, `float64` | The same dtype |
| 16-bit floats | `float32` |
| Integers | `float64` |

| `precision` | Working precision |
| --- | --- |
| `None` | The precision of the stored dtype |
| `"float32"` | `float32`. A `float64` input is cast to `float32`, and the outputs are `float32`. |
| `"float64"` | `float64` |

The weights, dual variables and gradients are returned in the stored dtype. Loss values are
always `float64`.

For `float32` inputs, `precision="float64"` keeps the state of the solver in `float64`. The
fit then converges further, and it needs more memory and time. Both modes check the duality
gap of the returned model in `float64`
([Precision](../notes/precision.md)).

```python
import numpy as np
import libsdca

rng = np.random.default_rng(0)
X32 = rng.normal(size=(300, 20)).astype(np.float32)
y = (X32 @ rng.normal(size=(20, 3))).argmax(axis=1)

model = libsdca.fit(X32, y)                        # float32 arrays and float32 work
exact = libsdca.fit(X32, y, precision="float64")   # float32 arrays, float64 work
```
