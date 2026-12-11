# C++ signal-processing APIs

Choose an interface by function: [OFDM](#ofdm), [AWGN](#awgn), or
[fading channel](#fading-channel).

GPU sample pointers refer to device memory. Sample counts count complex values,
not bytes. `Tcomplex` is `cuComplex` for FP32 or `__half2` for FP16. OFDM uses
the corresponding `Tscalar` (`float` or `__half`). The OFDM headers mark FP16
as untested. Keep caller-owned buffers alive while the objects use them, and
complete stream work before reading results on the host or releasing buffers.

## OFDM

### Modulation

Functions belong to `ofdm_modulate::ofdmModulate<Tscalar, Tcomplex>`.

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `ofdmModulate` (constructor) | Construct modulator | `cuphyCarrierPrms` (`cuphyCarrierPrms_t*`): host carrier parameters, retained for the object's lifetime.<br />`freqDataIn` (`Tcomplex*`): caller-owned GPU frequency-domain input.<br />`strm` (`cudaStream_t`): CUDA stream. | A modulator with an internally allocated time-domain GPU output buffer. | Input buffer size is not checked. |
| `run` | Process signal | `enableSwapTxRx` (`uint8_t`): `0` selects BS transmit layers. Nonzero selects UE transmit layers.<br />`strm` (`cudaStream_t`): execution stream. Neither argument has a default. | Returns `void`. Writes the IFFT result with cyclic prefixes into the internal output buffer. |  |
| `getTimeDataOut` | Access time output | None. | Returns `Tcomplex*`: the object-owned time-domain GPU output. | Do not free it separately. Released with the modulator. |
| `getTimeDataLen` | Inspect output size | None. | Returns `uint32_t`: total complex output samples across the transmit layers selected by the latest `run`. |  |
| `getEachSymbolLenWithCP` | Inspect symbol lengths | None. | Returns `std::vector<uint32_t>`: host vector of per-symbol sample lengths, including CP, for one layer. |  |
| `printTimeSample` | Print time samples | `printLen` (`int`, default `10`): number of samples to print. | Returns `void`. Prints time-domain samples. |  |
| `saveOfdmModToH5File` | Export modulation | `strm` (`cudaStream_t`): CUDA stream. | Returns `void`. Writes `ofdm_mod_swap0.h5` or `ofdm_mod_swap1.h5` according to the swap selection. |  |

### Demodulation

Functions belong to `ofdm_demodulate::ofdmDeModulate<Tscalar, Tcomplex>`.

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `ofdmDeModulate` (constructor) | Construct demodulator | `cuphyCarrierPrms` (`cuphyCarrierPrms_t*`): host carrier and PRACH parameters, retained for the object's lifetime.<br />`timeDataIn` (`Tcomplex*`): caller-owned GPU input including CP.<br />`freqDataOut` (`Tcomplex*`): caller-allocated GPU output.<br />`prach` (`bool`): select PRACH.<br />`perAntSamp` (`bool`): select samples per receive/transmit antenna pair for deriving the genie channel.<br />`strm` (`cudaStream_t`): CUDA stream. | A demodulator bound to the supplied buffers. | Input and output buffer sizes are not checked. |
| `run` | Process signal | `enableSwapTxRx` (`uint8_t`): `0` selects UE receive layers. Nonzero selects BS receive layers. PRACH forces the swap selection.<br />`strm` (`cudaStream_t`): execution stream. Neither argument has a default. | Returns `void`. Writes CP-removed FFT samples into `freqDataOut`. |  |
| `getFreqDataOut` | Access frequency output | None. | Returns `Tcomplex*`: the caller-owned `freqDataOut` buffer. | Caller retains ownership. |
| `printFreqSample` | Print frequency samples | `printLen` (`int`, default `10`): number of samples to print. | Returns `void`. Prints frequency-domain samples. |  |
| `saveOfdmDemodToH5File` | Export demodulation | `strm` (`cudaStream_t`): CUDA stream. | Returns `void`. Writes `ofdm_demod_swap0.h5` or `ofdm_demod_swap1.h5` according to the swap selection. |  |

For ordinary OFDM (`prach: false`, `perAntSamp: false`), frequency-domain
buffers contain `L * N_symbol_slot * N_sc` complex samples. Time-domain buffers
contain `L * (N_symbol_slot * N_FFT + totalCP)` complex samples. `L` is the
selected transmit or receive layer count, and `totalCP` sums the symbol CP
lengths. Frequency data is indexed by layer, symbol and subcarrier, with
subcarrier contiguous. PRACH and per-antenna processing use their corresponding
layouts. Use the same construction and execution stream or establish ordering
between streams.

## AWGN

Functions belong to `GauNoiseAdder<Tcomplex>`.

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `GauNoiseAdder` (constructor) | Construct noise adder | `nThreads` (`uint32_t`): number of random-generator states. Use a positive multiple of 256 to match the block size and state allocation.<br />`seed` (`int`): random seed.<br />`strm` (`cudaStream_t`): stream retained for initialization and noise additions. | A noise-adder object with initialized random-generator states. |  |
| `addNoise` | Add noise | `d_signal` (`Tcomplex*`): caller-owned GPU signal buffer, used for both input and output.<br />`signalSize` (`uint32_t`): number of complex samples.<br />`snr_db` (`float`): SNR in dB relative to unit average complex signal power. | Returns `void`. Overwrites `d_signal` with noisy samples and advances random-generator states. | No separate output buffer. |

The noise adder does not measure or normalize input signal power. Each real
and imaginary noise component has standard deviation
`sqrt(0.5 / pow(10, snr_db / 10))`. Account for input power when choosing
`snr_db` if average complex signal power differs from one.

## Fading channel

Functions belong to `fadingChan<Tcomplex>`.

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `fadingChan` (constructor) | Construct channel | `Tx` (`Tcomplex*`): caller-allocated GPU transmit buffer for the selected physical-channel layout.<br />`freqRx` (`Tcomplex*`): caller-allocated frequency-domain GPU receive output.<br />`strm` (`cudaStream_t`): retained execution stream.<br />`fadingMode` (`uint8_t`, default `1`): `0` AWGN, `1` TDL, `2` CDL.<br />`randSeed` (`uint16_t`, default `0`): random seed.<br />`phyChannType` (`uint8_t`, default `0`): `0` PUSCH, `1` PUCCH, `2` PRACH. | A channel object bound to the supplied buffers. | Their dimensions are not checked. |
| `setup` | Configure channel | `inputFile` (`hdf5hpp::hdf5_file&`): open HDF5 test vector containing `chan_pars`,<br />`carrier_pars` and mode-specific signal datasets.<br />`enableSwapTxRx` (`uint8_t`, default `0`): TX/RX swap selection. | Returns `void`. Loads configuration and signal data and initializes processing. | Call once successfully before `run`. A failed setup may be retried. |
| `run` | Process signal | `refTime0` (`double`, default `0.0`): transmit-symbol start time in seconds.<br />`targetSNR` (`float`, default `0.0f`): noise setting in dB using the AWGN unit-power convention.<br />`enableSwapTxRx` (`uint8_t`, default `0`): TX/RX swap selection, consistent with setup. | Returns `void`. Writes noisy frequency-domain receive samples into `freqRx`. Noise-free intermediate buffers are managed internally. |  |
| `calSnr` | Estimate SNR | `ofdmSymIdx` (`uint16_t`): zero-based symbol index, less than `N_symbol_slot`.<br />`startSC` (`uint16_t`): first subcarrier, inclusive.<br />`endSC` (`uint16_t`): end subcarrier, exclusive. Require `startSC < endSC <= N_sc`. | Returns `void`. Records a linear signal/noise power ratio per receive antenna internally. Signal power uses the selected subcarriers. Noise power uses all subcarriers of the selected symbol. Invalid ranges print a diagnostic without recording values. |  |
| `savefadingChanToH5File` | Export channel | None. | Returns `void`. Writes signal diagnostics to `fadingChanOuputData.h5`, overwriting an existing file. If SNR estimates exist, writes their linear ratios to `SNR.txt` and prints their average. | Values are not converted to dB. |

The caller allocates and releases `Tx` and `freqRx`. Match their dimensions to
the carrier, channel mode, swap selection and physical channel in the input
HDF5 test vector. The diagnostic filename `fadingChanOuputData.h5` preserves
the implementation's spelling.
