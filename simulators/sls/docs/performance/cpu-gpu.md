# CPU–GPU split

**4 workloads × two UMa backends × CPU/GPU tensors × three runs = 48 runs.**
Compare complete simulations, mean active slots, and individual components.

## Configurations compared

**PyTorch UMa** is the built-in PyTorch UMa channel (`channel.backend="native"`);
**GPU3GPP** is the NVIDIA GPU3GPP UMa channel (`channel.backend="gpu3gpp"`).
Configuration labels name the channel first and the simulation tensor device second.
GPU means PyTorch tensors on an NVIDIA GPU via CUDA, with the same simulator
source supporting CPU tensors.

| Configuration | Channel backend | Tensor device |
|---|---|---|
| **PyTorch UMa / CPU** | PyTorch UMa | CPU |
| **PyTorch UMa / GPU** | PyTorch UMa | GPU |
| **GPU3GPP / CPU** | GPU3GPP | CPU |
| **GPU3GPP / GPU** | GPU3GPP | GPU |

- **PyTorch UMa / GPU:** PyTorch channel tensor math runs on GPU; random draws and scheduling use CPU.
- **GPU3GPP / CPU is hybrid:** GPU3GPP generates channels on GPU and transfers them to CPU tensors. Only PyTorch UMa / CPU is CPU-only.
- **Compare placement within a backend.** Across backends, the same seed does not produce identical channels, schedules, or receiver work.

## Workloads and fixed settings

<div class="placement-workloads" markdown="1">

| Workload | Cells | UEs/cell | Total UEs |
|---|---:|---:|---:|
| Small | 3 | 3 | 9 |
| Dense | 3 | 10 | 30 |
| Multicell | 21 | 3 | 63 |
| Large | 21 | 10 | 210 |

Cell–UE links, radio resolution, and effective scheduler workers:

| Workload | Links | Bandwidth | FFT | Workers |
|---|---:|---:|---:|---:|
| Small | 27 | 10 MHz | 512 | 3 |
| Dense | 90 | 20 MHz | 1024 | 3 |
| Multicell | 1323 | 10 MHz | 512 | 21 |
| Large | 4410 | 20 MHz | 1024 | 21 |

</div>


??? info "Fixed radio and simulation settings"

    | Setting | Value |
    |---|---|
    | Precision | `float32` / `complex64` |
    | Channel | UMa; **per-subcarrier channels**; PyTorch UMa release 19 |
    | Layout | Finite; wrap-around disabled |
    | Antenna ports | 64 BS / 4 UE |
    | Subcarrier spacing | 30 kHz |
    | Channel coherence | One slot |
    | CSI | CSI-RS; rank up to 2; 0.010 s availability |
    | Scheduling | Greedy proportional fair |
    | Traffic / HARQ | Full buffer / off |
    | Number of slots | **5** |
    | Duplexing | FDD; all slots are active downlink slots |
    | Slot duration / simulated duration | 0.5 ms / 2.5 ms per run |
    | Seed | 0 |

### Threading used in this benchmark

| Component | Execution |
|---|---|
| Scheduler | 21 configured workers; capped at 3 or 21 cells |
| CPU tensor operations | **1 PyTorch intra-op thread** in every configuration |
| Receiver assembly | **Serial per-UE loop** for subcarrier channels |
| Python | Free-threaded; GIL disabled |

Receiver `num_threads=0` is the default, but its automatic three-worker path
requires GPU PRB/PRBG channels. It is not selected here. These results compare
placement with fixed settings; **they do not measure the fastest multithreaded CPU configuration**.

## Complete simulation comparison

- **Channel generation:** propagation coefficients; PyTorch channel fading/Doppler updates and FFTs.
- **Receiver/CSI:** covariance assembly, MMSE reception, CSI, and PHY abstraction.
- **Scheduler:** UE and precoder selection, timed separately.

Channel generation dominates with the PyTorch channel on CPU; receiver assembly dominates on GPU.

- **Times:** arithmetic means across three runs; 15 active slots in total.
- **Memory:** maximum observed across those runs.
- **Accounting:** phase totals reconcile before rounding.

!!! note "Scheduler placement"

    The greedy scheduler runs on CPU in every configuration. GPU configurations
    include state transfers to CPU and the return of scheduling decisions to GPU;
    PyTorch UMa channel generation and receiver/CSI tensor operations use the selected device.

=== "Simulation time"

    ![Complete simulation time breakdown for every workload and configuration.](../img/cpu-gpu-complete.svg)

    ??? abstract "View as a table"

        | Workload | Configuration | Mean complete run | Mean active slot |
        |---|---|---:|---:|
        | Small | PyTorch UMa / CPU | 2.909 s | 0.166 s |
        | Small | PyTorch UMa / GPU | 2.859 s | 0.050 s |
        | Small | GPU3GPP / CPU | 2.649 s | 0.082 s |
        | Small | GPU3GPP / GPU | 2.947 s | 0.087 s |
        | Dense | PyTorch UMa / CPU | 13.918 s | 1.332 s |
        | Dense | PyTorch UMa / GPU | 3.605 s | 0.140 s |
        | Dense | GPU3GPP / CPU | 11.629 s | 0.865 s |
        | Dense | GPU3GPP / GPU | 3.527 s | 0.192 s |
        | Multicell | PyTorch UMa / CPU | 41.245 s | 5.989 s |
        | Multicell | PyTorch UMa / GPU | 6.698 s | 0.293 s |
        | Multicell | GPU3GPP / CPU | 27.655 s | 2.117 s |
        | Multicell | GPU3GPP / GPU | 13.983 s | 0.374 s |
        | Large | PyTorch UMa / CPU | 293.990 s | 43.946 s |
        | Large | PyTorch UMa / GPU | 19.188 s | 1.443 s |
        | Large | GPU3GPP / CPU | 160.218 s | 17.357 s |
        | Large | GPU3GPP / GPU | 20.719 s | 1.462 s |

=== "Peak host RSS"

    ![Peak host RSS for every workload and configuration.](../img/cpu-gpu-host-memory.svg)

    ??? abstract "View as a table"

        | Workload | Configuration | Peak host RSS |
        |---|---|---:|
        | Small | PyTorch UMa / CPU | 0.91 GiB |
        | Small | PyTorch UMa / GPU | 2.22 GiB |
        | Small | GPU3GPP / CPU | 0.94 GiB |
        | Small | GPU3GPP / GPU | 2.05 GiB |
        | Dense | PyTorch UMa / CPU | 1.61 GiB |
        | Dense | PyTorch UMa / GPU | 2.21 GiB |
        | Dense | GPU3GPP / CPU | 1.17 GiB |
        | Dense | GPU3GPP / GPU | 2.04 GiB |
        | Multicell | PyTorch UMa / CPU | 9.65 GiB |
        | Multicell | PyTorch UMa / GPU | 2.26 GiB |
        | Multicell | GPU3GPP / CPU | 2.28 GiB |
        | Multicell | GPU3GPP / GPU | 2.09 GiB |
        | Large | PyTorch UMa / CPU | 40.54 GiB |
        | Large | PyTorch UMa / GPU | 2.35 GiB |
        | Large | GPU3GPP / CPU | 10.17 GiB |
        | Large | GPU3GPP / GPU | 2.16 GiB |

=== "Peak GPU memory"

    ![Observed peak GPU memory for every workload and configuration.](../img/cpu-gpu-gpu-memory.svg)

    ??? abstract "View as a table"

        | Workload | Configuration | Observed peak GPU memory |
        |---|---|---:|
        | Small | PyTorch UMa / CPU | 0.00 GiB |
        | Small | PyTorch UMa / GPU | 1.14 GiB |
        | Small | GPU3GPP / CPU | 0.76 GiB |
        | Small | GPU3GPP / GPU | 1.01 GiB |
        | Dense | PyTorch UMa / CPU | 0.00 GiB |
        | Dense | PyTorch UMa / GPU | 2.11 GiB |
        | Dense | GPU3GPP / CPU | 0.95 GiB |
        | Dense | GPU3GPP / GPU | 1.28 GiB |
        | Multicell | PyTorch UMa / CPU | 0.00 GiB |
        | Multicell | PyTorch UMa / GPU | 12.38 GiB |
        | Multicell | GPU3GPP / CPU | 3.64 GiB |
        | Multicell | GPU3GPP / GPU | 5.12 GiB |
        | Large | PyTorch UMa / CPU | 0.00 GiB |
        | Large | PyTorch UMa / GPU | 60.42 GiB |
        | Large | GPU3GPP / CPU | 11.50 GiB |
        | Large | GPU3GPP / GPU | 28.48 GiB |


=== "Simulation time per slot"

    ![Active-slot component breakdown for every workload and configuration, using a separate scale for each workload.](../img/cpu-gpu-slot.svg)

    Each panel has its own scale. The 15-slot average includes actual feedback
    occasions and scheduling outcomes.

### Placement speedup within each backend

CPU-tensor time divided by GPU-tensor time; values above 1 favor GPU. Both columns include the scheduler policy and actual transfers used by that configuration.

| Workload | PyTorch UMa: complete / active slot | GPU3GPP: complete / active slot |
|---|---:|---:|
| Small | 1.02× / 3.33× | 0.90× / 0.94× |
| Dense | 3.86× / 9.52× | 3.30× / 4.50× |
| Multicell | 6.16× / 20.47× | 1.98× / 5.66× |
| Large | 15.32× / 30.45× | 7.73× / 11.87× |

!!! note "GPU memory and bottlenecks"

    In the largest subcarrier workload, PyTorch channel on GPU used **60.4 GiB** peak GPU memory
    versus **28.5 GiB** for GPU3GPP with GPU tensors. Active-slot channel generation is
    currently **not the bottleneck** on either GPU path (10.7% and 15.6% of slot
    time); receiver assembly/covariance dominates. Initial channel/drop setup
    remains significant for short runs.


## Compared with Breakdown

Both use 21 cells, 210 UEs, GPU3GPP UMa, and the reference server GPU. Their receiver workloads differ:

| Setting / mean slot time | [Breakdown](profiling.md) | Large GPU3GPP / GPU here |
|---|---|---|
| Bandwidth / channel resolution | 100 MHz / PRBG | 20 MHz / subcarrier |
| Wrap-around | Enabled | Disabled |
| Scheduling allocations | 17 | 3 |
| Active slots per run | 10 | 5 |
| Receiver assembly | Batched; up to 3 workers | Serial per UE |
| Scheduler | 0.533 s | 0.106 s |
| Receiver / CSI | 0.147 s | 1.075 s |

Breakdown retains its published representative run; the current column uses three-run means.

- **Finer channel samples:** subcarrier processing does more frequency-domain covariance and matrix work, despite the lower bandwidth.
- **Different receiver path:** only GPU PRB/PRBG selects batched assembly and its worker pool. CSI-feedback occasions retain serial assembly to preserve shared RNG/output ordering.
- **Shorter run:** both runs include slot 0 CSI; its cost contributes twice as much to a five-slot average as to a ten-slot average.
- **The expensive block is assembly:** 0.976 s per slot, versus 0.009 s for the MMSE solve. The smaller scheduler time is consistent with fewer allocations.

The higher receiver cost is consistent with these execution paths; this comparison alone does not establish or rule out a regression.

??? info "Matched receiver check: 20 MHz, five slots"

    One fresh-process diagnostic per resolution; all other settings match Large GPU3GPP / GPU. Changing resolution also selects the corresponding receiver path and may change scheduling outcomes.

    | Resolution | Assembly workers | Receiver / CSI per slot | Complete active slot |
    |---|---|---:|---:|
    | subcarrier | 1; per-UE loop | 1.023 s | 1.410 s |
    | prbg | 1/3 | 0.147 s | 0.488 s |

    PRBG uses one assembly worker on feedback occasions and three otherwise. This diagnostic checks the expected path difference; it is separate from the 48-run placement averages.

    From `simulators/sls`, reproduce each fresh process with:

    ```bash
    uv run python benchmarks/bench_slot_breakdown.py receiver-check subcarrier --output receiver-subcarrier.json
    uv run python benchmarks/bench_slot_breakdown.py receiver-check prbg --output receiver-prbg.json
    ```

??? info "Block-by-block breakdowns"

    Choose a workload, then its simulation or active-slot breakdown. All four configurations use matching dimensions and thread settings.

    - **Simulation tables:** seconds and percentages of complete-run time.
    - **Slot tables:** seconds per active slot; percentages of active-slot time.

    === "Small"

        **Small: 3 cells, 9 UEs, 10 MHz**

        === "Simulation breakdown"

            | Block | PyTorch UMa / CPU | PyTorch UMa / GPU | GPU3GPP / CPU | GPU3GPP / GPU |
            |---|---:|---:|---:|---:|
            | **Complete simulation** | 2.9088 s (100.0%) | 2.8587 s (100.0%) | 2.6492 s (100.0%) | 2.9473 s (100.0%) |
            | **`gen_drop()`** | 1.6650 s (57.2%) | 2.2817 s (79.8%) | 1.8854 s (71.2%) | 2.0725 s (70.3%) |
            | &nbsp;&nbsp;Scene/UE setup, including initial parameter construction | 1.4953 s (51.4%) | 1.5658 s (54.8%) | 1.5251 s (57.6%) | 1.5533 s (52.7%) |
            | &nbsp;&nbsp;Simulation parameter rebuild / cached PHY tables | 0.0069 s (0.2%) | 0.0072 s (0.3%) | 0.0070 s (0.3%) | 0.0072 s (0.2%) |
            | &nbsp;&nbsp;Channel setup / initial samples / attachment | 0.1625 s (5.6%) | 0.7081 s (24.8%) | 0.3492 s (13.2%) | 0.5075 s (17.2%) |
            | &nbsp;&nbsp;Other drop setup | 0.0003 s (0.0%) | 0.0006 s (0.0%) | 0.0042 s (0.2%) | 0.0045 s (0.2%) |
            | **`run()`** | 1.2438 s (42.8%) | 0.5771 s (20.2%) | 0.7637 s (28.8%) | 0.8748 s (29.7%) |
            | &nbsp;&nbsp;**Initialization + CSI warm-up** | 0.4098 s (14.1%) | 0.3240 s (11.3%) | 0.3488 s (13.2%) | 0.4362 s (14.8%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Run parameters / validation | 0.0006 s (0.0%) | 0.0008 s (0.0%) | 0.0006 s (0.0%) | 0.0008 s (0.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Runtime state allocation | 0.0002 s (0.0%) | 0.0004 s (0.0%) | 0.0003 s (0.0%) | 0.0005 s (0.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Initial channel / CSI feedback | 0.4083 s (14.0%) | 0.3219 s (11.3%) | 0.3473 s (13.1%) | 0.4340 s (14.7%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Slot runtime initialization | 0.0002 s (0.0%) | 0.0004 s (0.0%) | 0.0002 s (0.0%) | 0.0004 s (0.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Other initialization | 0.0005 s (0.0%) | 0.0005 s (0.0%) | 0.0004 s (0.0%) | 0.0005 s (0.0%) |
            | &nbsp;&nbsp;**All 5 slots** | 0.8303 s (28.5%) | 0.2494 s (8.7%) | 0.4111 s (15.5%) | 0.4364 s (14.8%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Scheduler | 0.0603 s (2.1%) | 0.0799 s (2.8%) | 0.0621 s (2.3%) | 0.0858 s (2.9%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Channel generation | 0.4913 s (16.9%) | 0.0063 s (0.2%) | 0.1044 s (3.9%) | 0.0618 s (2.1%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Receiver + CSI, excluding channel | 0.2720 s (9.3%) | 0.1215 s (4.3%) | 0.2364 s (8.9%) | 0.2466 s (8.4%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Other slot work | 0.0068 s (0.2%) | 0.0417 s (1.5%) | 0.0082 s (0.3%) | 0.0423 s (1.4%) |
            | &nbsp;&nbsp;Finalization + results | 0.0037 s (0.1%) | 0.0037 s (0.1%) | 0.0039 s (0.1%) | 0.0022 s (0.1%) |

        === "Active-slot breakdown"

            | Exclusive block | PyTorch UMa / CPU | PyTorch UMa / GPU | GPU3GPP / CPU | GPU3GPP / GPU |
            |---|---:|---:|---:|---:|
            | **Complete active slot** | 0.166069 s (100.0%) | 0.049887 s (100.0%) | 0.082213 s (100.0%) | 0.087283 s (100.0%) |
            | Scheduler: per-cell loop | 0.010738 s (6.5%) | 0.009059 s (18.2%) | 0.010962 s (13.3%) | 0.010210 s (11.7%) |
            | Scheduler: state staging / commit / other | 0.001318 s (0.8%) | 0.006919 s (13.9%) | 0.001456 s (1.8%) | 0.006945 s (8.0%) |
            | Channel generation / output transfer | 0.098262 s (59.2%) | 0.001263 s (2.5%) | 0.020886 s (25.4%) | 0.012361 s (14.2%) |
            | Receiver assembly / covariance | 0.014077 s (8.5%) | 0.010911 s (21.9%) | 0.013679 s (16.6%) | 0.028108 s (32.2%) |
            | CSI feedback generation | 0.030464 s (18.3%) | 0.004993 s (10.0%) | 0.030580 s (37.2%) | 0.005301 s (6.1%) |
            | Batched MMSE solve | 0.003878 s (2.3%) | 0.000767 s (1.5%) | 0.001368 s (1.7%) | 0.000804 s (0.9%) |
            | PHY abstraction / HARQ combine | 0.000877 s (0.5%) | 0.007427 s (14.9%) | 0.000899 s (1.1%) | 0.014893 s (17.1%) |
            | Other receiver work | 0.005097 s (3.1%) | 0.000205 s (0.4%) | 0.000750 s (0.9%) | 0.000210 s (0.2%) |
            | Traffic advance | 0.000022 s (0.0%) | 0.000058 s (0.1%) | 0.000035 s (0.0%) | 0.000060 s (0.1%) |
            | Receiver prefetch / eligibility | 0.000366 s (0.2%) | 0.005968 s (12.0%) | 0.000425 s (0.5%) | 0.006049 s (6.9%) |
            | HARQ state update | 0.000180 s (0.1%) | 0.000496 s (1.0%) | 0.000202 s (0.2%) | 0.000510 s (0.6%) |
            | OLLA feedback update | 0.000182 s (0.1%) | 0.000444 s (0.9%) | 0.000212 s (0.3%) | 0.000444 s (0.5%) |
            | Statistics / KPI accumulation | 0.000497 s (0.3%) | 0.001143 s (2.3%) | 0.000569 s (0.7%) | 0.001156 s (1.3%) |
            | Other slot control | 0.000112 s (0.1%) | 0.000234 s (0.5%) | 0.000190 s (0.2%) | 0.000232 s (0.3%) |

    === "Dense"

        **Dense: 3 cells, 30 UEs, 20 MHz**

        === "Simulation breakdown"

            | Block | PyTorch UMa / CPU | PyTorch UMa / GPU | GPU3GPP / CPU | GPU3GPP / GPU |
            |---|---:|---:|---:|---:|
            | **Complete simulation** | 13.9179 s (100.0%) | 3.6049 s (100.0%) | 11.6291 s (100.0%) | 3.5273 s (100.0%) |
            | **`gen_drop()`** | 2.3592 s (17.0%) | 2.5251 s (70.0%) | 2.1402 s (18.4%) | 2.0716 s (58.7%) |
            | &nbsp;&nbsp;Scene/UE setup, including initial parameter construction | 1.4753 s (10.6%) | 1.5446 s (42.8%) | 1.5167 s (13.0%) | 1.5274 s (43.3%) |
            | &nbsp;&nbsp;Simulation parameter rebuild / cached PHY tables | 0.0173 s (0.1%) | 0.0174 s (0.5%) | 0.0171 s (0.1%) | 0.0175 s (0.5%) |
            | &nbsp;&nbsp;Channel setup / initial samples / attachment | 0.8662 s (6.2%) | 0.9624 s (26.7%) | 0.6021 s (5.2%) | 0.5220 s (14.8%) |
            | &nbsp;&nbsp;Other drop setup | 0.0003 s (0.0%) | 0.0006 s (0.0%) | 0.0042 s (0.0%) | 0.0047 s (0.1%) |
            | **`run()`** | 11.5587 s (83.0%) | 1.0799 s (30.0%) | 9.4889 s (81.6%) | 1.4557 s (41.3%) |
            | &nbsp;&nbsp;**Initialization + CSI warm-up** | 4.8954 s (35.2%) | 0.3771 s (10.5%) | 5.1628 s (44.4%) | 0.4927 s (14.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Run parameters / validation | 0.0009 s (0.0%) | 0.0011 s (0.0%) | 0.0009 s (0.0%) | 0.0011 s (0.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Runtime state allocation | 0.0020 s (0.0%) | 0.0004 s (0.0%) | 0.0024 s (0.0%) | 0.0005 s (0.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Initial channel / CSI feedback | 4.8899 s (35.1%) | 0.3744 s (10.4%) | 5.1587 s (44.4%) | 0.4898 s (13.9%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Slot runtime initialization | 0.0003 s (0.0%) | 0.0007 s (0.0%) | 0.0003 s (0.0%) | 0.0007 s (0.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Other initialization | 0.0023 s (0.0%) | 0.0005 s (0.0%) | 0.0004 s (0.0%) | 0.0005 s (0.0%) |
            | &nbsp;&nbsp;**All 5 slots** | 6.6601 s (47.9%) | 0.6999 s (19.4%) | 4.3235 s (37.2%) | 0.9607 s (27.2%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Scheduler | 0.2396 s (1.7%) | 0.2623 s (7.3%) | 0.2870 s (2.5%) | 0.3083 s (8.7%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Channel generation | 3.7624 s (27.0%) | 0.0132 s (0.4%) | 0.9138 s (7.9%) | 0.0688 s (2.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Receiver + CSI, excluding channel | 2.6421 s (19.0%) | 0.3715 s (10.3%) | 3.1042 s (26.7%) | 0.5296 s (15.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Other slot work | 0.0160 s (0.1%) | 0.0529 s (1.5%) | 0.0185 s (0.2%) | 0.0541 s (1.5%) |
            | &nbsp;&nbsp;Finalization + results | 0.0032 s (0.0%) | 0.0028 s (0.1%) | 0.0026 s (0.0%) | 0.0023 s (0.1%) |

        === "Active-slot breakdown"

            | Exclusive block | PyTorch UMa / CPU | PyTorch UMa / GPU | GPU3GPP / CPU | GPU3GPP / GPU |
            |---|---:|---:|---:|---:|
            | **Complete active slot** | 1.332021 s (100.0%) | 0.139975 s (100.0%) | 0.864691 s (100.0%) | 0.192149 s (100.0%) |
            | Scheduler: per-cell loop | 0.045096 s (3.4%) | 0.043671 s (31.2%) | 0.054303 s (6.3%) | 0.052766 s (27.5%) |
            | Scheduler: state staging / commit / other | 0.002829 s (0.2%) | 0.008792 s (6.3%) | 0.003088 s (0.4%) | 0.008886 s (4.6%) |
            | Channel generation / output transfer | 0.752474 s (56.5%) | 0.002636 s (1.9%) | 0.182759 s (21.1%) | 0.013765 s (7.2%) |
            | Receiver assembly / covariance | 0.102815 s (7.7%) | 0.055795 s (39.9%) | 0.110295 s (12.8%) | 0.079660 s (41.5%) |
            | CSI feedback generation | 0.410144 s (30.8%) | 0.009092 s (6.5%) | 0.493709 s (57.1%) | 0.009197 s (4.8%) |
            | Batched MMSE solve | 0.005408 s (0.4%) | 0.000932 s (0.7%) | 0.006504 s (0.8%) | 0.001001 s (0.5%) |
            | PHY abstraction / HARQ combine | 0.001440 s (0.1%) | 0.008017 s (5.7%) | 0.001546 s (0.2%) | 0.015587 s (8.1%) |
            | Other receiver work | 0.008617 s (0.6%) | 0.000456 s (0.3%) | 0.008781 s (1.0%) | 0.000467 s (0.2%) |
            | Traffic advance | 0.000026 s (0.0%) | 0.000063 s (0.0%) | 0.000039 s (0.0%) | 0.000067 s (0.0%) |
            | Receiver prefetch / eligibility | 0.000863 s (0.1%) | 0.007405 s (5.3%) | 0.000954 s (0.1%) | 0.007569 s (3.9%) |
            | HARQ state update | 0.000355 s (0.0%) | 0.000534 s (0.4%) | 0.000377 s (0.0%) | 0.000550 s (0.3%) |
            | OLLA feedback update | 0.000720 s (0.1%) | 0.000491 s (0.4%) | 0.000901 s (0.1%) | 0.000500 s (0.3%) |
            | Statistics / KPI accumulation | 0.001080 s (0.1%) | 0.001816 s (1.3%) | 0.001198 s (0.1%) | 0.001855 s (1.0%) |
            | Other slot control | 0.000154 s (0.0%) | 0.000274 s (0.2%) | 0.000236 s (0.0%) | 0.000279 s (0.1%) |

    === "Multi-cell"

        **Multi-cell: 21 cells, 63 UEs, 10 MHz**

        === "Simulation breakdown"

            | Block | PyTorch UMa / CPU | PyTorch UMa / GPU | GPU3GPP / CPU | GPU3GPP / GPU |
            |---|---:|---:|---:|---:|
            | **Complete simulation** | 41.2455 s (100.0%) | 6.6984 s (100.0%) | 27.6553 s (100.0%) | 13.9829 s (100.0%) |
            | **`gen_drop()`** | 8.5232 s (20.7%) | 4.5876 s (68.5%) | 12.9687 s (46.9%) | 11.3046 s (80.8%) |
            | &nbsp;&nbsp;Scene/UE setup, including initial parameter construction | 1.4938 s (3.6%) | 1.5819 s (23.6%) | 1.5502 s (5.6%) | 1.5640 s (11.2%) |
            | &nbsp;&nbsp;Simulation parameter rebuild / cached PHY tables | 0.0068 s (0.0%) | 0.0073 s (0.1%) | 0.0070 s (0.0%) | 0.0073 s (0.1%) |
            | &nbsp;&nbsp;Channel setup / initial samples / attachment | 7.0223 s (17.0%) | 2.9978 s (44.8%) | 11.4073 s (41.2%) | 9.7289 s (69.6%) |
            | &nbsp;&nbsp;Other drop setup | 0.0003 s (0.0%) | 0.0006 s (0.0%) | 0.0042 s (0.0%) | 0.0045 s (0.0%) |
            | **`run()`** | 32.7223 s (79.3%) | 2.1108 s (31.5%) | 14.6865 s (53.1%) | 2.6783 s (19.2%) |
            | &nbsp;&nbsp;**Initialization + CSI warm-up** | 2.7638 s (6.7%) | 0.6422 s (9.6%) | 4.0918 s (14.8%) | 0.7988 s (5.7%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Run parameters / validation | 0.0007 s (0.0%) | 0.0009 s (0.0%) | 0.0011 s (0.0%) | 0.0013 s (0.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Runtime state allocation | 0.0006 s (0.0%) | 0.0004 s (0.0%) | 0.0011 s (0.0%) | 0.0006 s (0.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Initial channel / CSI feedback | 2.7604 s (6.7%) | 0.6387 s (9.5%) | 4.0883 s (14.8%) | 0.7947 s (5.7%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Slot runtime initialization | 0.0006 s (0.0%) | 0.0016 s (0.0%) | 0.0006 s (0.0%) | 0.0015 s (0.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Other initialization | 0.0015 s (0.0%) | 0.0006 s (0.0%) | 0.0007 s (0.0%) | 0.0008 s (0.0%) |
            | &nbsp;&nbsp;**All 5 slots** | 29.9452 s (72.6%) | 1.4628 s (21.8%) | 10.5842 s (38.3%) | 1.8715 s (13.4%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Scheduler | 0.1357 s (0.3%) | 0.1750 s (2.6%) | 0.1690 s (0.6%) | 0.1937 s (1.4%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Channel generation | 26.5872 s (64.5%) | 0.1242 s (1.9%) | 6.4771 s (23.4%) | 0.3305 s (2.4%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Receiver + CSI, excluding channel | 3.1942 s (7.7%) | 1.0349 s (15.4%) | 3.9056 s (14.1%) | 1.2218 s (8.7%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Other slot work | 0.0280 s (0.1%) | 0.1288 s (1.9%) | 0.0325 s (0.1%) | 0.1255 s (0.9%) |
            | &nbsp;&nbsp;Finalization + results | 0.0132 s (0.0%) | 0.0058 s (0.1%) | 0.0105 s (0.0%) | 0.0080 s (0.1%) |

        === "Active-slot breakdown"

            | Exclusive block | PyTorch UMa / CPU | PyTorch UMa / GPU | GPU3GPP / CPU | GPU3GPP / GPU |
            |---|---:|---:|---:|---:|
            | **Complete active slot** | 5.989035 s (100.0%) | 0.292569 s (100.0%) | 2.116844 s (100.0%) | 0.374298 s (100.0%) |
            | Scheduler: per-cell loop | 0.021918 s (0.4%) | 0.023594 s (8.1%) | 0.027817 s (1.3%) | 0.027125 s (7.2%) |
            | Scheduler: state staging / commit / other | 0.005232 s (0.1%) | 0.011404 s (3.9%) | 0.005976 s (0.3%) | 0.011624 s (3.1%) |
            | Channel generation / output transfer | 5.317437 s (88.8%) | 0.024840 s (8.5%) | 1.295430 s (61.2%) | 0.066091 s (17.7%) |
            | Receiver assembly / covariance | 0.356084 s (5.9%) | 0.176412 s (60.3%) | 0.415934 s (19.6%) | 0.206245 s (55.1%) |
            | CSI feedback generation | 0.219562 s (3.7%) | 0.020262 s (6.9%) | 0.294720 s (13.9%) | 0.020113 s (5.4%) |
            | Batched MMSE solve | 0.007084 s (0.1%) | 0.000990 s (0.3%) | 0.007263 s (0.3%) | 0.001016 s (0.3%) |
            | PHY abstraction / HARQ combine | 0.002004 s (0.0%) | 0.008573 s (2.9%) | 0.002193 s (0.1%) | 0.016248 s (4.3%) |
            | Other receiver work | 0.054111 s (0.9%) | 0.000737 s (0.3%) | 0.061011 s (2.9%) | 0.000743 s (0.2%) |
            | Traffic advance | 0.000027 s (0.0%) | 0.000073 s (0.0%) | 0.000040 s (0.0%) | 0.000080 s (0.0%) |
            | Receiver prefetch / eligibility | 0.001449 s (0.0%) | 0.017410 s (6.0%) | 0.001612 s (0.1%) | 0.016921 s (4.5%) |
            | HARQ state update | 0.000324 s (0.0%) | 0.000542 s (0.2%) | 0.000346 s (0.0%) | 0.000557 s (0.1%) |
            | OLLA feedback update | 0.000890 s (0.0%) | 0.000520 s (0.2%) | 0.001080 s (0.1%) | 0.000514 s (0.1%) |
            | Statistics / KPI accumulation | 0.002723 s (0.0%) | 0.006619 s (2.3%) | 0.003164 s (0.1%) | 0.006465 s (1.7%) |
            | Other slot control | 0.000190 s (0.0%) | 0.000592 s (0.2%) | 0.000257 s (0.0%) | 0.000559 s (0.1%) |

    === "Large"

        **Large: 21 cells, 210 UEs, 20 MHz**

        === "Simulation breakdown"

            | Block | PyTorch UMa / CPU | PyTorch UMa / GPU | GPU3GPP / CPU | GPU3GPP / GPU |
            |---|---:|---:|---:|---:|
            | **Complete simulation** | 293.9905 s (100.0%) | 19.1876 s (100.0%) | 160.2184 s (100.0%) | 20.7188 s (100.0%) |
            | **`gen_drop()`** | 48.2720 s (16.4%) | 10.4729 s (54.6%) | 28.8796 s (18.0%) | 11.6081 s (56.0%) |
            | &nbsp;&nbsp;Scene/UE setup, including initial parameter construction | 1.5439 s (0.5%) | 1.6165 s (8.4%) | 1.5539 s (1.0%) | 1.5680 s (7.6%) |
            | &nbsp;&nbsp;Simulation parameter rebuild / cached PHY tables | 0.0172 s (0.0%) | 0.0175 s (0.1%) | 0.0173 s (0.0%) | 0.0176 s (0.1%) |
            | &nbsp;&nbsp;Channel setup / initial samples / attachment | 46.7106 s (15.9%) | 8.8382 s (46.1%) | 27.3029 s (17.0%) | 10.0171 s (48.3%) |
            | &nbsp;&nbsp;Other drop setup | 0.0003 s (0.0%) | 0.0006 s (0.0%) | 0.0054 s (0.0%) | 0.0054 s (0.0%) |
            | **`run()`** | 245.7184 s (83.6%) | 8.7147 s (45.4%) | 131.3389 s (82.0%) | 9.1107 s (44.0%) |
            | &nbsp;&nbsp;**Initialization + CSI warm-up** | 25.9769 s (8.8%) | 1.4929 s (7.8%) | 44.5399 s (27.8%) | 1.7942 s (8.7%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Run parameters / validation | 0.0012 s (0.0%) | 0.0021 s (0.0%) | 0.0017 s (0.0%) | 0.0022 s (0.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Runtime state allocation | 0.0086 s (0.0%) | 0.0008 s (0.0%) | 0.0251 s (0.0%) | 0.0008 s (0.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Initial channel / CSI feedback | 25.6518 s (8.7%) | 1.4841 s (7.7%) | 44.5106 s (27.8%) | 1.7855 s (8.6%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Slot runtime initialization | 0.0015 s (0.0%) | 0.0044 s (0.0%) | 0.0015 s (0.0%) | 0.0045 s (0.0%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Other initialization | 0.3138 s (0.1%) | 0.0015 s (0.0%) | 0.0010 s (0.0%) | 0.0012 s (0.0%) |
            | &nbsp;&nbsp;**All 5 slots** | 219.7313 s (74.7%) | 7.2152 s (37.6%) | 86.7867 s (54.2%) | 7.3107 s (35.3%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Scheduler | 0.5931 s (0.2%) | 0.5640 s (2.9%) | 0.5141 s (0.3%) | 0.5285 s (2.6%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Channel generation | 181.4600 s (61.7%) | 0.7709 s (4.0%) | 41.2429 s (25.7%) | 1.1415 s (5.5%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Receiver + CSI, excluding channel | 37.5632 s (12.8%) | 5.5992 s (29.2%) | 44.9156 s (28.0%) | 5.3743 s (25.9%) |
            | &nbsp;&nbsp;&nbsp;&nbsp;Other slot work | 0.1150 s (0.0%) | 0.2812 s (1.5%) | 0.1142 s (0.1%) | 0.2663 s (1.3%) |
            | &nbsp;&nbsp;Finalization + results | 0.0101 s (0.0%) | 0.0066 s (0.0%) | 0.0122 s (0.0%) | 0.0058 s (0.0%) |

        === "Active-slot breakdown"

            | Exclusive block | PyTorch UMa / CPU | PyTorch UMa / GPU | GPU3GPP / CPU | GPU3GPP / GPU |
            |---|---:|---:|---:|---:|
            | **Complete active slot** | 43.946268 s (100.0%) | 1.443048 s (100.0%) | 17.357349 s (100.0%) | 1.462133 s (100.0%) |
            | Scheduler: per-cell loop | 0.099096 s (0.2%) | 0.086167 s (6.0%) | 0.085664 s (0.5%) | 0.080041 s (5.5%) |
            | Scheduler: state staging / commit / other | 0.019520 s (0.0%) | 0.026643 s (1.8%) | 0.017151 s (0.1%) | 0.025649 s (1.8%) |
            | Channel generation / output transfer | 36.292002 s (82.6%) | 0.154171 s (10.7%) | 8.248573 s (47.5%) | 0.228306 s (15.6%) |
            | Receiver assembly / covariance | 5.013843 s (11.4%) | 1.024714 s (71.0%) | 5.187918 s (29.9%) | 0.975927 s (66.7%) |
            | CSI feedback generation | 2.138690 s (4.9%) | 0.069034 s (4.8%) | 3.360130 s (19.4%) | 0.066328 s (4.5%) |
            | Batched MMSE solve | 0.065206 s (0.1%) | 0.009322 s (0.6%) | 0.065663 s (0.4%) | 0.008991 s (0.6%) |
            | PHY abstraction / HARQ combine | 0.006495 s (0.0%) | 0.013629 s (0.9%) | 0.006335 s (0.0%) | 0.020856 s (1.4%) |
            | Other receiver work | 0.288410 s (0.7%) | 0.003136 s (0.2%) | 0.363079 s (2.1%) | 0.002766 s (0.2%) |
            | Traffic advance | 0.000045 s (0.0%) | 0.000111 s (0.0%) | 0.000053 s (0.0%) | 0.000093 s (0.0%) |
            | Receiver prefetch / eligibility | 0.007895 s (0.0%) | 0.040609 s (2.8%) | 0.006495 s (0.0%) | 0.038671 s (2.6%) |
            | HARQ state update | 0.002181 s (0.0%) | 0.000837 s (0.1%) | 0.001567 s (0.0%) | 0.000764 s (0.1%) |
            | OLLA feedback update | 0.005017 s (0.0%) | 0.000874 s (0.1%) | 0.005624 s (0.0%) | 0.000782 s (0.1%) |
            | Statistics / KPI accumulation | 0.007407 s (0.0%) | 0.012559 s (0.9%) | 0.007612 s (0.0%) | 0.012002 s (0.8%) |
            | Other slot control | 0.000462 s (0.0%) | 0.001242 s (0.1%) | 0.001487 s (0.0%) | 0.000957 s (0.1%) |

??? info "Timer boundaries and accounting"

    | Block | Includes |
    |---|---|
    | Scene / UE setup | Geometry and first parameter/PHY-table construction |
    | Parameter rebuild | Subsequent simulation parameter construction |
    | Initial channel / attachment | Channel construction, samples, and attachment in `gen_drop()` |
    | Run initialization | Runtime state, initial channel/CSI feedback, and slot setup |
    | Active-slot channel | Streamed chunk production and output transfers; stops before receiver consumption |
    | Receiver assembly | Covariance and matrix assembly; nested CSI generation excluded |
    | Other receiver | Chunk bookkeeping and feedback-report merging |
    | Scheduler staging / commit | Offload boundary and surrounding bookkeeping; not transfers alone |

    - Channel time is subtracted from the inclusive receiver timer.
    - MMSE, PHY/HARQ combine, and CSI generation have separate rows.
    - Leaf rows add to their parent before rounding; do not add parents to children.
    - Times measure software phases, including host work and GPU waits; they are not utilization percentages.
    - HARQ-off and full-buffer hooks are included; OLLA and KPI updates remain enabled.

## Measurement method and limits

These methods and backend layouts describe the placement matrix above.

- **Repetitions:** three fresh processes; configuration order rotates. The same seed measures runtime variation, not radio-statistical uncertainty or a confidence interval.
- **Warm-up:** no warm-up simulation. Initialization and initial CSI remain included; disk and driver caches are uncontrolled.
- **Timing overhead:** GPU synchronization at component boundaries charges work to its producer but serializes execution. These are instrumented times.
- **Excluded startup:** imports, interpreter startup, and the initial GPU synchronization. Lazy work inside `gen_drop()` or `run()` remains included.
- **Host memory:** process peak RSS, including imported libraries.
- **GPU memory:** process samples from `nvidia-smi` about every 0.250 s plus polling overhead, including CuPy allocations. Short peaks may be missed.
- **Devices:** one GPU; PyTorch UMa / CPU hides GPU and leaves it uninitialized. No measured run failed or timed out.
- **Backend layouts in the original placement matrix:** the PyTorch channel materialized an all-UE channel tensor; GPU3GPP streamed UE chunks.
- **Scope:** topology, density, and bandwidth vary together. These are not single-axis scaling points or predictions for arbitrary configurations; see [Scaling](scaling.md) for separate sweeps.

## Reproduce

On Linux, start from the SDK repository root:

```bash
cd simulators/sls
uv sync
nvidia-smi
uv run python benchmarks/bench_slot_breakdown.py placement \
  --repeats 3 --slots 5 --scheduler-threads 21 --torch-threads 1 \
  --output placement.json
uv run python benchmarks/render_placement_report.py --input placement.json
```

- **Resume:** `--resume`, with matching settings, simulator revision, helper source, and CPU/GPU environment; each sample is saved immediately.
- **Subset:** `--workloads small dense` or `--arms native-cpu native-cuda`.
- **Scheduler:** `--scheduler-threads 0` is automatic; `1` is serial. The published sweep uses 21.
- **Failures:** recorded as errors or 900 s timeouts, never as successful timings.

Benchmark commands save component timers, workers, dimensions, and memory in
local JSON files. These files are inputs to the report generator; the published
page and figures do not load them. Rerunning produces new measurements rather
than recovering the original samples.

To include the matched receiver diagnostic when rendering, pass its two local
outputs with `--receiver-checks receiver-subcarrier.json receiver-prbg.json`.

## Machine and software

The placement matrix was measured on **27 October 2026**, Linux, using simulator base commit
`5983c6ce` with the proposed benchmark instrumentation and unchanged simulator
implementation.

| Resource | Setting |
|---|---|
| CPU | 2 × Intel(R) Xeon(R) Gold 6336Y CPU @ 2.40GHz; 48 physical cores; 1 thread(s)/core |
| Host RAM | 503 GiB |
| GPU used | One NVIDIA RTX PRO 6000 Blackwell Server Edition; 95.6 GiB visible; CUDA:0 |
| Preflight | GPU 0: 0% utilization, 3 MiB; GPU 1: 0% utilization, 3 MiB |
| Python | 3.14.7; GIL disabled in every measured child |
| PyTorch / CUDA | 2.13.0+cu132 / 13.2 |
| NVIDIA driver | 610.43.02 |

Hardware, host load, backend output, precision, threading and frequency
resolution affect the result. Rerun the same matrix on the target machine.


## Conclusions: when to use CPU or GPU

For the measured five-slot simulations, the choice is:

1. **Small: CPU is sufficient.** At 3 cells, 9 UEs, and 10 MHz, PyTorch channel on CPU and GPU both finish in about 2.9 s. GPU gives little complete-run benefit.
2. **Dense: GPU gives a clear saving.** At 3 cells, 30 UEs, and 20 MHz, the PyTorch channel drops from 13.918 s to 3.605 s (3.86× faster). GPU3GPP also benefits: 3.30× faster with GPU tensors.
3. **21-cell workloads: favor GPU.** The PyTorch channel is 6.16× faster on GPU at 63 UEs and 15.32× faster at 210 UEs. GPU memory capacity becomes a practical constraint.

![PyTorch UMa complete-run means for CPU and GPU across all four workloads, with GPU speedups.](../img/cpu-gpu-summary.svg)

Each pair compares the same PyTorch channel workload on CPU and GPU. Times include setup and all five slots; the axis is logarithmic. Speedup is CPU time divided by GPU time.

!!! tip "Which operations benefit from GPU?"

    **Large tensor operations benefit most:** channel fading/Doppler updates and FFTs, receiver matrix products/covariance assembly, CSI feedback, and batched MMSE solves.

    Largest PyTorch channel workload; mean wall time for the indicated scope. This benchmark runs once per drop: UE attachment happens inside `gen_drop()`, and initial CSI feedback happens when `run()` starts. Active-slot rows are per slot.

    | Operation | Scope | CPU | GPU |
    |---|---|---:|---:|
    | Initial channel / attachment | Once per drop | 46.711 s | 8.838 s |
    | Initial channel / CSI feedback | Once per drop | 25.652 s | 1.484 s |
    | Channel synthesis / FFT | Per active slot | 36.292 s | 0.154 s |
    | Matrix / covariance assembly | Per active slot | 5.014 s | 1.025 s |
    | CSI feedback | Per active slot | 2.139 s | 0.069 s |
    | Batched MMSE solve | Per active slot | 0.065 s | 0.009 s |

    Initial channel/attachment setup is 5.29× faster on GPU, and initial channel/CSI feedback is 17.28× faster. These setup phases combine channel and receiver work; they are not additional isolated kernels.

    **The greedy scheduler stays on CPU**, using its worker threads in every configuration; this comparison does not test a GPU scheduler. Small control/bookkeeping and PHY phases do not show the same gains. Receiver assembly remains the largest active-slot cost on GPU even after its speedup.


## Run length: projected time and savings

Same PyTorch channel on CPU and GPU: **21 cells, 10 UEs/cell, 20 MHz**. Channels are computed **per subcarrier**. All slots are active downlink slots. The toggle changes only the plots; the table below shows both duration and slot count.

At 30 kHz subcarrier spacing, **one slot is 0.5 ms**; 1,000 slots represent 0.5 s and 10,000 slots represent 5 s in this benchmark. A 1 ms slot applies at 15 kHz.

These are **linear projections from the measured five-slot averages**, including setup once: `T(N) = T(5) − 5 × mean_slot_time + N × mean_slot_time`. The model reproduces the measured five-slot total; other run lengths have not been measured here. It assumes unchanged average work per slot. Longer runs change CSI frequency in the average, scheduling outcomes, retained-result memory, and potentially runtime; these are estimates, not steady-state measurements or evidence that a long run fits in memory.

=== "Slots"

    ![Projected CPU and GPU runtime and speedup by slots.](../img/cpu-gpu-run-slots.svg)

=== "Simulated duration"

    ![Projected CPU and GPU runtime and speedup by simulated duration.](../img/cpu-gpu-run-duration.svg)

| Simulated duration | Slots | CPU wall time | GPU wall time | Time saved | Speedup |
|---|---:|---:|---:|---:|---:|
| 10 ms | 20 | 15.89 min | 40.83 s | 15.21 min | 23.34× |
| 50 ms | 100 | 1.24 h | 2.60 min | 1.20 h | 28.60× |
| 100 ms | 200 | 2.46 h | 5.01 min | 2.38 h | 29.49× |
| 1 s | 2,000 | 1.02 d | 48.30 min | 23.63 h | 30.35× |
| 10 s | 20,000 | 10.17 d | 8.02 h | 9.84 d | 30.44× |
| 1 min | 120,000 | 61.04 d | 2.00 d | 59.03 d | 30.45× |

!!! tip "Time saved per additional slot"

    For this 21-cell, 210-UE workload, the measured active-slot averages are **43.946 s on CPU** and **1.443 s on GPU**: **42.50 s saved per additional slot** (30.45×). Setup is charged separately in the projections above.

    Measured on **one GPU**; multiple GPUs could run independent trials in parallel. Scaling was not measured.

??? question "How about scenarios that don't fit in memory?"

    **21 cells, 50 UEs/cell, 100 MHz:** 1,050 UEs; per-subcarrier channels (FFT 4,096); float32/complex64. The full channel tensor alone would occupy about **172 GiB**, before working buffers. That exceeds the **95.6 GiB** available on the GPU used here; the host has **503 GiB RAM**.

    Both channel backends generate and consume channels in **UE chunks**. Memory checks size chunks using available RAM on CPU or VRAM on GPU. Persistent channel state and the working buffers for at least one UE must still fit.

    One measured run of **10 active downlink slots** (5 ms) per configuration. Other radio settings and hardware match the comparison above.

    | Configuration | Median active slot | Complete simulation | Peak host RSS | Peak GPU memory |
    |---|---:|---:|---:|---:|
    | PyTorch UMa / CPU | 168.190 s | 2,453.706 s | 280.49 GiB | — |
    | GPU3GPP / GPU | 6.288 s | 96.209 s | 3.02 GiB | 36.18 GiB |

    CPU uses **8 PyTorch intra-op threads**, GPU **1**; both use **21 scheduler workers**. CPU automatically streamed **210–350 UEs per slot chunk** with memory checks enabled. GPU3GPP used **one GPU** with a benchmark-only **50-UE chunk cap** after automatic VRAM sizing failed. Medians cover all 10 slots; complete time includes setup. GPU peaks are sampled; backends produce different channel realizations.
