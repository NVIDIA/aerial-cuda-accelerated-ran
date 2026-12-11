# Device and dtype

`RuntimeContext` is the immutable device and precision selection owned by a
simulation. Real and complex precision are paired; different simulations can
use different contexts in one process.

::: aerial_sls.runtime
