# Python API

The Python package provides native bindings and higher-level wrappers for channel simulation and signal processing. The native bindings expose configuration objects, GPU buffers, and CUDA streams. The wrappers manage channel setup and arrays for common workflows.

| Interface | Purpose |
| --- | --- |
| [Native bindings](/api-reference/python/native) | Configure and run the native models and signal-processing components. |
| [Wrapper API](/api-reference/python/wrappers) | Use `FadingChannel` and `StatisticalChannel` with higher-level configuration and array handling. |

For installation requirements, see [Installation](/installation#python). Native operations require valid buffers and streams for the duration of execution. Synchronize external CUDA work before passing data to the model.

## Buffers and CUDA streams

Native Python OFDM and fading getters can return views that change after a
later run. Free-threaded Python getters return owned GPU snapshots. The
individual API pages describe buffer ownership and output behavior for each
interface. Keep streams and buffers valid until the operations using them
have completed, and synchronize external CUDA work before passing data between
components.
