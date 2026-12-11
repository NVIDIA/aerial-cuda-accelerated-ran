# harq

HARQ model interfaces, protocol state transitions, and concrete combining
policies. The user-facing `Harq` configuration block remains in the
[public API](public.md#harq).

::: aerial_sls.harq
    options:
      filters:
        - "!^Harq$"
        - "!^_"
