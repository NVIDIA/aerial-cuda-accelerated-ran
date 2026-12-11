# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Clamp-site registry shared by QAT conversion."""

from __future__ import annotations

# ----------------------------------------------------------------------------- clamp-site registry
# pn_sat sites: name -> (C, consumer, consumer kind, s2d factor between PN and consumer, kernel)
PN_SAT = {
    'embed.proj.v4_dn': (16, 'embed.proj.v4_dconv1', 'conv_zero', 1, 'K0'),
    'enc_stages.1.swin.blocks.0.norm': (64, 'enc_stages.1.swin.blocks.0.dense', 'bd', 1, 'K2'),
    'bottleneck.swin.blocks.0.norm': (128, 'bottleneck.swin.blocks.0.dense', 'bd', 1, 'K4'),
    'dec_stages.0.up.skip_norm': (256, 'dec_stages.0.up.skip_geglu_dw.0', 'bd', 1, 'K5'),
    'dec_stages.1.up.skip_norm': (128, 'dec_stages.1.up.cg_reduce', 'bd', 4, 'K7'),
    'dec_stages.1.swin.blocks.0.norm': (64, 'dec_stages.1.swin.blocks.0.dense', 'bd', 1, 'K8'),
    'dec_stages.2.up.skip_norm': (64, 'dec_stages.2.up.cg_reduce', 'bd', 4, 'K9'),
    'embed_skip_feat.direct_norm._pw': (32, None, 'gelu', 1, 'K11'),
}
SWIN = {   # swin block prefix -> (C, ffn kind, kernel)
    'enc_stages.0.swin.block': (32, 'gelu', 'K1'),
    'enc_stages.2.swin.block': (128, 'gelu', 'K3'),
    'dec_stages.0.swin.block': (128, 'gelu', 'K6'),
    'dec_stages.2.swin.block': (32, 'geglu', 'K10'),
}
GMC = {'dec_stages.2.swin.block.feed_forward': (64, 'K10')}   # gated width 64
TANH = {'enc_stages.1.swin.blocks.0.beta': 'K2', 'bottleneck.swin.blocks.0.beta': 'K4',
        'dec_stages.0.up.soft_clamp_beta': 'K5', 'dec_stages.1.up.cg_geglu_beta': 'K7',
        'dec_stages.1.swin.blocks.0.beta': 'K8'}

def site_family(site: str) -> str:
    if site in PN_SAT:
        return 'pn'
    if '#' in site:
        return 'guard'
    return 'gmc'

def all_sites() -> list[str]:
    s = list(PN_SAT)
    for b in SWIN:
        s += [b + '#attn', b + '#ffn']
    return s + list(GMC)
