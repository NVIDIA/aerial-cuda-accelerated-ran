# Signal processing

gpu3GPPChan includes GPU signal-processing components that can be used with the channel models. They convert OFDM signals between frequency and time domains, add Gaussian noise, and apply link-level fading to input samples.

| Component | Function | Example target |
| --- | --- | --- |
| OFDM modulation and demodulation | Convert frequency-domain symbols to time-domain OFDM samples and back. | `ofdm_mod_demod` |
| Gaussian noise adder | Add noise to a GPU signal at a specified signal-to-noise ratio (SNR). | `gau_noise_adder_ex` |
| Combined fading channel | Process a signal using the AWGN, TDL, or CDL link-level path. | `fading_chan_ex` |

## OFDM modulation and demodulation

The OFDM modulator maps frequency-domain input into time-domain samples using an inverse FFT and cyclic-prefix insertion. The demodulator removes the cyclic prefix and uses an FFT to produce frequency-domain samples. These components convert between resource-grid and time-domain representations.

Configure carrier parameters such as the FFT size, number of subcarriers, numerology, cyclic-prefix type, sample rate, and antenna or layer counts. The C++ interfaces are `ofdmModulate` and `ofdmDeModulate`. Their Python counterparts are `OfdmModulate` and `OfdmDeModulate`, configured with `CarrierParams`.

The modulator provides the time-domain output, its total length, and the length of each OFDM symbol including its cyclic prefix. The demodulator writes the frequency-domain output to the supplied buffer. The native API also provides a TX/RX swap option. The demodulator accepts PRACH and per-antenna sample options.

The `ofdm_mod_demod` example exercises modulation and demodulation using generated samples or an HDF5 test vector. See the [C++ API](/api-reference/cpp/signal-processing), [Python native API](/api-reference/python/native#ofdm-and-noise), and [examples guide](/tutorials/cpp#example-programs) for inputs and calls.

## Gaussian noise adder

`GauNoiseAdder` adds Gaussian noise in place to a GPU signal buffer. Create the noise generator with a thread count, random seed, and CUDA stream, then provide the signal, sample count, and SNR in dB to `addNoise` in C++ or `add_noise` in Python. The input buffer is modified by the call.

The `gau_noise_adder_ex` example creates a signal, adds noise, and reports an empirical SNR. Its `-n` option selects the number of samples and `-s` selects the SNR in dB. Use `-h` to see the available options.

## Combined fading and noise

The C++ `fadingChan` interface combines link-level channel processing with noise. It is configured from an HDF5 input and supports AWGN, TDL, and CDL modes. A caller supplies a reference time, SNR, and TX/RX swap setting when running the channel. The interface also provides SNR estimation and diagnostic HDF5 output.

The `fading_chan_ex` example uses an HDF5 test vector. Its `-m` option selects AWGN (`0`), TDL (`1`), or CDL (`2`). The example also accepts a random seed, TTI count, and PHY channel type. Run it with `-h` for its complete options.

For Python applications, `FadingChannel` provides a higher-level interface for TDL and CDL processing. Its `run` method accepts a frequency-domain input array, TTI index, and SNR, and returns a frequency-domain output array. The input shape is `(n_cell, n_ue, n_tx_ant, n_symbol, n_sc)`. The output uses `n_rx_ant` in place of `n_tx_ant`. Set `disable_noise=True` when constructing `FadingChannel` to skip noise addition. See the [Python wrapper API](/api-reference/python/wrappers) and the [Python TDL tutorial](/tutorials/python) for configuration and usage.
