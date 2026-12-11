# ML Beamforming for DL SRS based BF Overview

## Description:  
ML Beamforming computes optimal precoder weights for SRS based DL beamforming  
ML Beamforming for DL SRS based BF was developed by NVIDIA as a part of Custom Model.  
_This model is for research and development only._  


### License/Terms of Use:
NVIDIA Licensing/Terms and conditions
### Deployment Geography:  
Global

### Use Case:  
Telecom operators and gNB vendors use this for advanced beamforming to improve spectral efficiency  
  

### Release Date:  <br>
Build.Nvidia.com: Not released <br>
Github: Not released <br>
Hugging Face: Not released <br>
NGC: Not released <br>
Other: 10/09/2026, internal research model in the MLsim repository. No public model-hub release. <br>

## Reference(s):
[An Iteratively Weighted MMSE Approach to Distributed Sum-Utility Maximization for a MIMO Interfering Broadcast Channel](https://ieeexplore.ieee.org/document/5756489/)  

## Model Architecture:   
**Architecture Type:** Transformer   
**Network Architecture:** Token transformer  
**Base model:** None. This model was built from scratch and is not fine-tuned from a pretrained or foundation model.  
**Number of model parameters:** 20K params  

## Input:  
**Input Type(s):** Tabular  
**Input Format(s):** Tensor  
**Input Parameters:** N-Dimensional (ND)  
**Other Properties Related to Input:** SRS channel needs to be preprocessed to the required dimensions  
  

## Output:  
**Output Type(s):** Tabular  
**Output Format:** Vector  
**Output Parameters:** N-Dimensional (ND)  
**Other Properties Related to Output:** Precoder weights that need to be applied in DL  
   

Our AI models are designed and/or optimized to run on NVIDIA GPU-accelerated systems. By leveraging NVIDIA's hardware (e.g. GPU cores) and software frameworks (e.g., CUDA libraries), the model achieves faster training and inference times compared to CPU-only solutions.

## Software Integration:
**Runtime Engine(s):** Transformers    
**Supported Hardware Microarchitecture Compatibility:**
* NVIDIA Ampere
* NVIDIA Blackwell
* NVIDIA Hopper
* NVIDIA Jetson
* NVIDIA Lovelace
* NVIDIA Pascal
* NVIDIA Turing
* NVIDIA Volta

**Supported Operating System(s):**
* Linux
* Linux 4 Tegra

The integration of foundation and fine-tuned models into AI systems requires additional testing using use-case-specific data to ensure safe and effective deployment. Following the V-model methodology, iterative testing and validation at both unit and system levels are essential to mitigate risks, meet technical and functional requirements, and ensure compliance with safety and ethical standards before deployment.  


## Model Version(s): 
v1  

v1 replaces the classical downlink beamforming function call. The caller passes the preprocessed SRS channel to the model and applies the returned precoder weights on the downlink, in place of a classical precoder such as regularized zero-forcing or WMMSE.  
 
## Training, Testing, and Evaluation Datasets:  


## Training Dataset:

**Data Modality:** <br>
* Audio: not used <br>
* Image: not used <br>
* Text: not used <br>
* Video: not used <br>
* Other: wireless channel matrices (synthetic SRS channel estimates) <br>

**Other Training Data Size:** 1 GB  
**Data Collection Method by dataset:** Synthetic  
**Labeling Method by dataset:** Synthetic  
**Properties:** 1 GB of synthetic SRS channel matrices generated with the NVIDIA Sionna channel simulator. Labels are synthetic downlink precoder targets computed on those same channels. There are no field captures and no sensors.

### Testing Dataset:

**Data Collection Method by dataset:** Synthetic  
**Labeling Method by dataset:** Synthetic  
**Properties:** Held-out synthetic SRS channel matrices from the same Sionna generator as the training set, with synthetic downlink precoder labels. This is not a measured dataset and it does not have a separate published size.

### Evaluation Dataset:
**Benchmark Score:** None  
| Benchmark | Metric | Score |
| --- | --- | --- |
| Sum Rate | Mutual Information | 180 bps/Hz |   

**Data Collection Method by dataset:** Synthetic  
**Labeling Method by dataset:** Synthetic  
**Properties:** Synthetic evaluation channels from the NVIDIA Sionna channel simulator. The score above is sum-rate mutual information on those channels.



## Inference:
**Acceleration Engine:** PyTorch, TensorRT
**Test Hardware Set-Up:**
**test_hardware:** NVIDIA Blackwell RTX PRO 6000

Trained and tested on an NVIDIA RTX PRO 6000 Blackwell GPU. The model can also run on the other NVIDIA platforms listed under Software Integration.

## Ethical Considerations:
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications.  Developers should work with their internal model team to ensure this model meets requirements for the relevant industry and use case and addresses unforeseen product misuse.  
For more detailed information on ethical considerations for this model, please see the [Model Card++ Bias, Explainability, Safety & Security, and Privacy Subcards](ml-bf-model-card-subcards/): [Bias](ml-bf-model-card-subcards/bias.md), [Explainability](ml-bf-model-card-subcards/explainability.md), [Safety & Security](ml-bf-model-card-subcards/safety_security.md), and [Privacy](ml-bf-model-card-subcards/privacy.md).  
Please report model quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://www.nvidia.com/en-us/support/submit-security-vulnerability/).

**Generated by NVIDIA Model Card Generator Toolkit.**
