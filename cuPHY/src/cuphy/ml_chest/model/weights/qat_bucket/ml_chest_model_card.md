# Model Overview

## Description:  

A Swin Transformer Unet neural network to estimate the DMRS (Demodulation Reference Signal) channel in 5G New Radio (NR) systems.  
Swin Transformer Unet based DMRS Channel Estimator was developed by NVIDIA.  
This model is ready for commercial or non-commercial use.

The model uses type-aware band-edge padding and quantization-aware training (QAT)
for mixed-precision deployment. Checkpoint identity, training settings and export
details are maintained with the packaged weights.

### License/Terms of Use:

Apache-2.0

### Deployment Geography:  

Global

### Use Case:

Any customer that uses Aerial SDK for 5G systems may use this model.
The model estimates the uplink channel of the Physical Uplink Shared Channel (PUSCH) from the DMRS least-squares (LS) channel estimates of a 4T4R (four transmit, four receive antennas) base station.
It covers user equipment (UE) groups with one or two layers, four receive antennas, Type-1 single-symbol DMRS with up to two DMRS occasions, cyclic prefix orthogonal frequency-division multiplexing (CP-OFDM) waveform and allocations of up to 273 physical resource blocks (PRBs).
In the cuPHY PUSCH receive pipeline it replaces multistage minimum mean square error (MMSE) channel estimation for those UE groups; other UE groups fall back to MMSE automatically.
The cuPHY machine learning (ML) runtime requires an NVIDIA GPU with compute capability 12.x, such as NVIDIA RTX PRO Blackwell or NVIDIA DGX Spark.
In the Aerial link-level simulator (LLS) it generates PUSCH test vectors and supports wireless performance benchmarking.


### Release Date:

**GitHub:** 12/07/2026 via [https://github.com/NVIDIA/aerial-cuda-accelerated-ran](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)  



## Model Architecture:   

**Architecture Type:** Transformer  
**Network Architecture:** Swin Transformer Unet  
**Number of model parameters:** 871K  

The deployed chain uses FP8 quantization with selected FP16 operations and FP16
model input/output. Exported activation bounds and quantization parameters must
match the runtime's numerical contract; checkpoint-specific transformations are
documented in the weight provenance.

## Input:  

**Input Type(s):** Other: WirelessSignal  
**Input Format(s):** Tensor  
**Input Parameters:** Two-Dimensional (2D)  
**Other Properties Related to Input:** FP16 tensor of shape `[B][F][8]` holding DMRS least-squares (LS) channel estimates (four real and four imaginary receive-antenna channels per pilot subcarrier). Accepted window lengths `F` are 192, 384, 768 and 1664 pilot rows, covering allocations of up to 32, 64, 128 and 273 PRBs respectively. Pre-processing: type-aware band-edge padding, followed by RMS normalization to unit RMS over the padded window.  

Each sample represents one layer at one DMRS occasion. The wrapper picks the
smallest window that fits the allocation, places the allocation on a whole-PRB
boundary, and pads by repeating edge pairs for CDM layers and single edge rows
for FDM/SIMO. The PyTorch reference and the CUDA wrapper must use the same
type-aware padding.


## Output:  

**Output Type(s):** Other: NumericalValuesForTheEstimatedChannel  
**Output Format:** Tensor  
**Output Parameters:** Two-Dimensional (2D)  
**Other Properties Related to Output:** FP16 tensor of shape `[B][F][8]` with the same window length `F` and channel layout as the input (four real and four imaginary receive-antenna channels). Values are refined channel estimates on the padded DMRS pilot grid, in the RMS-normalized scale of the input. Post-processing: the wrapper crops the allocation, interpolates to the full subcarrier grid, and restores the physical LS scale.  


Our AI models are designed and/or optimized to run on NVIDIA GPU-accelerated systems. By leveraging NVIDIA's hardware (e.g. GPU cores) and software frameworks (e.g., CUDA libraries), the model achieves faster training and inference times compared to CPU-only solutions.

## Software Integration:

**Runtime Engine(s):** cuPHY `libml_chest_runtime.so` for native inference; PyTorch for the Aerial LLS reference.

**Supported Hardware Microarchitecture Compatibility:**
* NVIDIA Ampere
* NVIDIA Blackwell
* NVIDIA Hopper

The cuPHY ML runtime requires NVIDIA Blackwell GPUs with compute capability 12.x, such as NVIDIA RTX PRO Blackwell and NVIDIA DGX Spark. Aerial LLS PyTorch test vector generation runs on all three architectures.

**Supported Operating System(s):**
* Linux

The integration of foundation and fine-tuned models into AI systems requires additional testing using use-case-specific data to ensure safe and effective deployment. Following the V-model methodology, iterative testing and validation at both unit and system levels are essential to mitigate risks, meet technical and functional requirements, and ensure compliance with safety and ethical standards before deployment.  


## Model Version(s): 

**Model release:** 3.3.3.

This card describes the model architecture, supported inputs and deployment
behavior. See [PROVENANCE.md](PROVENANCE.md) for the packaged checkpoint,
source revision, weight fingerprint, training recipe, export settings and
verification scope. The PyTorch bundle manifest records its corresponding
runtime payloads and preprocessing contract.

The model is integrated into Aerial SDK: the PyTorch model in Aerial LLS for test vector (TV) generation and wireless performance benchmarking, and a CUDA implementation in the cuPHY PUSCH receive pipeline.  

## Training, Testing, and Evaluation Datasets:  


### Training Dataset:

**Data Modality:** Other: 3GPPchannelModelData  

**Other Training Data Size:** 275,968 PUSCH slot records: 192,000 single-layer SIMO, 41,984 two-layer CDM and 41,984 two-layer FDM.

**Data Collection Method by dataset:** Synthetic  
**Labeling Method by dataset:** Synthetic  
**Properties:**
* **Data count:** 275,968 PUSCH slot records (192,000 SIMO, 41,984 CDM on DMRS ports {0,1}, 41,984 FDM on DMRS ports {0,2}). Each record carries two DMRS symbols per layer.
* **Modality:** Numerical tensors of complex-valued frequency-domain wireless channels.
* **Nature of content:** Uplink PUSCH channels generated with the 3rd Generation Partnership Project (3GPP) TR 38.901 Urban Macro (UMa) channel model in Sionna. The carrier is 3.5 GHz with 30 kHz subcarrier spacing and a 273-PRB grid. The base station has four receive antennas (a 1×2×2 dual-polarized array); the UE has one or two antennas. Doppler shift is up to 300 Hz, and SNR is drawn uniformly from −10 to 30 dB. Inputs are noisy DMRS least-squares (LS) estimates on 1638 pilot subcarriers, and labels are the noiseless simulated channel.
* **Linguistic characteristics:** Not Applicable. The data are numerical channel samples and contain no natural language, text or speech.

Training covers SIMO, CDM and FDM channel-estimation configurations. Training and
deployment must use matching padding and normalization. Quantization-aware
training accounts for the FP8 and FP16 inference numerics; the sampling mixture
and fine-tuning schedule are recorded for each checkpoint.

### Testing Dataset:

**Data Collection Method by dataset:** Synthetic  
**Labeling Method by dataset:** Synthetic  
**Properties:**
* **Data count:** 25,600 single-layer SIMO PUSCH slot records, held out from training and used for validation and checkpoint selection.
* **Modality:** Numerical tensors of complex-valued frequency-domain wireless channels.
* **Nature of content:** The same 3GPP TR 38.901 UMa generation settings as the SIMO training data, with an independent random seed. Inputs are noisy DMRS LS estimates, and labels are the noiseless simulated channel.
* **Linguistic characteristics:** Not Applicable. The data are numerical channel samples and contain no natural language, text or speech.

### Evaluation Dataset:

**Benchmark Score:**  

| Evaluation | Metric | Reporting scope |
| --- | --- | --- |
| System-level simulations | UE throughput | Measure for the deployed checkpoint and system configuration. |
| Link-level simulations | Normalized mean square error (NMSE) | Measure for the checkpoint, SNR, channel profile and PRB allocation. |

Report scores and evaluation conditions with the corresponding checkpoint.
Comparisons between the native implementation and its matching reference check
numerical agreement; throughput and channel-estimation accuracy require separate
system-level and link-level evaluation.

**Data Collection Method by dataset:** Synthetic  
**Labeling Method by dataset:** Synthetic  
**Properties:**
* **Data count:** 88,064 held-out PUSCH slot records: 64,000 single-layer SIMO, 12,032 two-layer CDM and 12,032 two-layer FDM.
* **Modality:** Numerical tensors of complex-valued frequency-domain wireless channels.
* **Nature of content:** The same 3GPP TR 38.901 UMa generation settings as the training data, with independent random seeds. SNR is swept over discrete or cyclic uniform levels from −10 to 30 dB, so NMSE can be reported per SNR and per PRB allocation. Inputs are noisy DMRS LS estimates, and labels are the noiseless simulated channel.
* **Linguistic characteristics:** Not Applicable. The data are numerical channel samples and contain no natural language, text or speech.



## Inference:

**Acceleration Engine:** In-tree CUDA kernels with FP8 QAT weights and selected FP16 operations; PyTorch for the Aerial LLS reference.

**Test Hardware:**  
* NVIDIA Blackwell RTX PRO 4500

## Ethical Considerations:

NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications.  Developers should work with their internal model team to ensure this model meets requirements for the relevant industry and use case and addresses unforeseen product misuse.  
For more detailed information on ethical considerations for this model, please see the [Model Card++ Bias, Explainability, Safety & Security, and Privacy Subcards](#bias).  
Please report model quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://www.nvidia.com/en-us/support/submit-security-vulnerability/).

## Bias

| Field | Response |
| --- | --- |
| Participation considerations from adversely impacted groups [protected classes](https://www.senate.ca.gov/content/protected-classes) in model design and testing: | Not Applicable |
| Measures taken to mitigate against unwanted bias: | Not Applicable |
| Bias Metric (If Measured): | Not Applicable |

## Explainability

| Field | Response |
| --- | --- |
| Intended Task/Domain: | PUSCH channel estimation for 5G NR base stations. |
| Model Type: | Swin Transformer Unet |
| Intended Users: | Developers and researchers who build or evaluate 5G NR physical-layer software with Aerial SDK. |
| Output: | Tensor of the estimated channel response. |
| Describe how the model works: | The model takes DMRS least-squares channel estimates after type-aware padding and padded-window RMS normalization, then outputs refined pilot-grid estimates. The wrapper crops, interpolates and restores their physical scale. |
| Name the adversely impacted groups this has been tested to deliver comparable outcomes regardless of: | Not Applicable |
| Technical Limitations & Mitigation: | The model covers UE groups with one or two layers, four receive antennas, Type-1 single-symbol DMRS with up to two DMRS occasions, CP-OFDM waveform and allocations of up to 273 PRBs; other UE groups fall back to MMSE channel estimation. The model was trained on synthetic 3GPP channel models, so its accuracy on field channels can differ and should be validated for each deployment. |
| Verified to have met prescribed NVIDIA quality standards: | Yes |
| Performance Metrics: | Normalized mean square error (NMSE) of the channel estimate, UE throughput |
| Potential Known Risks: | Inaccurate channel estimates can increase the block error rate and reduce UE throughput. |
| Licensing: | Apache-2.0 |

## Safety & Security

| Field | Response |
| --- | --- |
| Model Application Field(s): | Critical infrastructure |
| Describe the life critical impact (if present): | Not Applicable |
| Use Case Restrictions: | Abide by the Apache-2.0 license. |
| Model and dataset restrictions: | The training data are synthetic and contain no personal or proprietary data. |

## Privacy

### Privacy Statement

The datasets used to train this model were reviewed before release. Please review NVIDIA’s Privacy Policy (https://www.nvidia.com/en-us/about-nvidia/privacy-policy/) for more information.

**Generated by NVIDIA Model Card Generator Toolkit.**
