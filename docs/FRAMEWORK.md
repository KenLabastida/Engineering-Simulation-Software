# Extending the software

| Block | File | To add one |
| --- | --- | --- |
| Drivers: what a user sets on an inlet, outlet or heater | `backend/framework/drivers.py` | Add an entry to `DRIVERS` and one line in `resolve_driver` |
| Components: fans, pumps, filters, valves | `backend/framework/components.py` | `register(ComponentType(...))` with a flow-to-pressure function |
| Solvers | `backend/framework/solvers.py` | A class with `available`, `problems` and `run`, then `register(...)` |
| Result checks | `backend/framework/checks.py` | Add a rule to `check_flow` |

The interface reads `/api/framework` and builds its forms from it, so new drivers and components
appear without UI changes. A solver must list in `problems` anything it would otherwise ignore, so
unsupported requests are refused instead of giving a wrong number.

Example: a turbine that takes 20 kPa at 0.1 m³/s

```python
register(ComponentType(
    "turbine", "Simple turbine", "resistance", "Takes energy from the flow.",
    [_f("k", "Loss coefficient K", "", 60.0)], loss_k=lambda p: p["k"]))
```

Not built yet: the ram pump as a component in the main workspace, a component builder in the
interface, rotating machines, and time-dependent 3D runs.
