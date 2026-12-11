# MGX ARC-Pro NIC ports and timing paths

Observed on both nodes of a back-to-back pair (CX8 FW 40.97.5572, ascending
port order, `REAL_TIME_CLOCK_ENABLE=1` on all three NICs).

## NIC -> PCI -> ports -> PHC -> DPLL

| NIC | PCI | Ports (.func) | PHC | 1PPS to DPLL | 1PPS from DPLL |
|---|---|---|---|---|---|
| **NIC0** (QSFP) | `0002:03:00` | `aerial00` (.0), `aerial01` (.1) | `/dev/ptp0` | IN0_N | OUT4 |
| **NIC1** | `0002:09:00` | `eno3np0` (.0) … `eno10np7` (.7) | `/dev/ptp1` | IN0_P | OUT5 |
| **NIC2** | `0002:0a:00` | `eno11np0` (.0) … `eno18np7` (.7) | `/dev/ptp2` | IN1_N | OUT6 |

With real-time-clock mode every PF of a NIC shares one PHC. The PHC index is
probe-order dependent, so the scripts resolve it per interface with `ethtool -T`.
With the mode disabled each NIC1/NIC2 PF gets its own PHC (up to 16 in total),
and the client DPLL cannot hold the 1PPS of a NIC whose PHC ptp4l is steering.

Check / enable (the change applies at the next reboot; a warm reboot is enough):

```bash
for b in 0002:03:00.0 0002:09:00.0 0002:0a:00.0; do
  echo -n "$b: "; sudo mlxconfig -d $b -e q REAL_TIME_CLOCK_ENABLE | awk '/REAL_TIME_CLOCK_ENABLE/{print "current="$(NF-1)}'
done
sudo mlxconfig -y -d <pci> set REAL_TIME_CLOCK_ENABLE=1
```

## Front-panel label -> NIC / PF

| Label | NIC | Cage | PCI | iface (default name) |
|---|---|---|---|---|
| P8, P9 | NIC0 | QSFP-112 | 0002:03:00.0/.1 | aerial00, aerial01 |
| P0, P2, P4, P6 | NIC1 | SFP-112 (fast) | 0002:09:00.0/.2/.4/.6 | eno3np0, eno5np2, eno7np4, eno9np6 |
| P1, P3, P5, P7 | NIC1 | SFP-10/25 (slow) | 0002:09:00.1/.3/.5/.7 | eno4np1, eno6np3, eno8np5, eno10np7 |
| P10, P12, P14, P16 | NIC2 | SFP-112 (fast) | 0002:0a:00.0/.2/.4/.6 | eno11np0, eno13np2, eno15np4, eno17np6 |
| P11, P13, P15, P17 | NIC2 | SFP-10/25 (slow) | 0002:0a:00.1/.3/.5/.7 | eno12np1, eno14np3, eno16np5, eno18np7 |

## Back-to-back cabling

| Link | Port | Medium |
|---|---|---|
| NIC0 | P8 `aerial00` <-> P8 `aerial00` | 400G copper DAC |
| NIC1 | P0 `eno3np0` <-> P0 `eno3np0` | 25G optics |
| NIC2 | P10 `eno11np0` <-> P10 `eno11np0` | 25G optics |

The SFP ports come up admin-down after a power cycle. `ptp4l_role.sh` brings
each listed interface up, and `lls-c1-links.service` (installed by
`setup_pps.sh`) does it at every boot.

## Commands

```bash
# server: PPS-mode GM over all NICs (GNSS -> ts2phc disciplines every NIC PHC)
sudo ./test_b2b_ptp.sh --role server --pps --iface "aerial00 eno3np0 eno11np0"

# client: each NIC in turn becomes the PLLB reference and the ptp4l slave port
sudo ./test_b2b_ptp.sh --role client --pps --cycle "aerial00 eno3np0 eno11np0"

# one-shot bring-up: server primary NIC0 (first --iface), client primary NIC1
sudo ./setup_pps.sh --role server --iface aerial00 --iface eno3np0 --iface eno11np0
sudo ./setup_pps.sh --role client --iface eno3np0
```
