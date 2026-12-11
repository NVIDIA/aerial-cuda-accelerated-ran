# CRN GPU memory management

This note describes the allocation and CPU-staging strategy implemented in
[`sls_chan_crn.cu`](sls_chan_src/sls_chan_crn.cu). CRN generation temporarily
stores some fields in CPU RAM when needed to make room for GPU FFT workspace,
then restores them to the GPU for simulation. For calibration requirements and
configuration guidance, see the
[test README](../test/README.md#gpu-memory-requirements).

**CPU staging reduces the generation peak, not the final GPU memory requirement.**
All CRN fields must fit in GPU memory for simulation. Fields share a packed GPU
allocation to avoid per-field allocator padding. If the fields, metadata and FFT
workspace fit together, generation needs no host field copies. Otherwise, when
capacity permits, generation reuses the tail of the field bank for FFT scratch.
Fields that would overlap that scratch are generated on the GPU into a temporary
output field and copied through a pinned transfer buffer to CPU RAM. After the
FFT plan and scratch resources are released, those fields are uploaded to their
final GPU locations.

The staging size is chosen automatically from available GPU memory, including
reusable CRN allocations. The layout reserves FFT scratch plus alignment padding
in the bank and keeps as many whole fields as fit before that region; the
remaining fields are staged on the CPU. The capacity check also accounts for
metadata and one temporary GPU output field. The simulator logs the staged field
bytes. Host RAM must accommodate those copies, the pinned transfer buffer and
the rest of the process; available host RAM is not checked by this decision.
Host field copies and FFT scratch are released after construction/reset, and the
pinned buffer is reduced to metadata size. GPU random sequences, FFT sizes,
field identities and spatial-consistency settings are unchanged.


The fallback applies to spatial-consistency levels 1 and 2, which generate
spatial fields using FFTs. Level 0 uses independent link samples and skips the
spatial FFT, so it has no FFT workspace peak to remove. At every level, retained
fields and metadata must fit in GPU memory. Staging also requires room for the
FFT scratch and one temporary GPU output field; otherwise generation reports
insufficient GPU memory before allocating the bank.

GPU host field copies belong to one regeneration attempt, separate from retained
CPU-backend fields. Only the current staged suffix is restored, and its host
copies are released on success or exception so retries cannot restore stale
data. The temporary GPU output field is owned by the FFT workspace; its stream
fence runs before the plan and device buffers are destroyed, including during
exception unwinding. Staged resets preserve device allocations whose sizes
match the requested layout and release mismatched allocations before requesting
replacements.
