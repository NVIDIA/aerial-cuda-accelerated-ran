# PUSCH DFT estimator vectors

These are synthetic, complex64 reference vectors for type-1 PUSCH DMRS at
30 kHz subcarrier spacing and eight allocated PRBs. The six files cover one
and two layers, virtual PRBs enabled and disabled, time OCC, and two DMRS
frequency grids. Each file contains received DMRS samples, unit DMRS
references, LS values, timing offset, and the final channel estimate. The
single-grid files also contain the first receive stream's truncated delay
taps and noise variance.

The received samples were generated from sums of complex exponentials, so
they contain no captured user or network data. The reference outputs were
computed independently of aerial_lls. The tests compare DFT estimates to these
vectors with a complex64 tolerance of 4e-6.
