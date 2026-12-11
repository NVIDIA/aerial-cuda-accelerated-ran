/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

 #pragma once

 #include "api.h"
 #include "cumac.h"

 // cuMAC namespace
 namespace cumac {

 class cpuMatAlg {
 public:
    cpuMatAlg();
    ~cpuMatAlg();

    // column-major matrix access
    // multiply matrices A and B
    static void matMultiplication_ab(cuComplex* A, int A_R, int A_C, cuComplex* B, int B_C, cuComplex* Result);
    // multiply matrices A^H and B
    static void matMultiplication_aHb(cuComplex* A, int A_R, int A_C, cuComplex* B, int B_C, cuComplex* Result);
    // multiply matrices A^H and A
    static void matMultiplication_aHa(cuComplex* A, int A_R, int A_C, cuComplex* Result);
    // multiply matrices A and A^H
    static void matMultiplication_aaH(cuComplex* A, int A_R, int A_C, cuComplex* Result);
    // compute AxA^H + B, and store the result in B
    static void matMultiplication_aaHplusb(cuComplex* A, int A_R, int A_C, cuComplex* Result);
    // inverse matrix A 
    // ToFix: Current implemention has precision issue
    static void matInverse(cuComplex* A, int A_D, cuComplex* Result);
    // Explicit FMA variants used by the column-major MMSE-IRC references.
    static void matMultiplication_ab_mmseIrc(cuComplex* A, int A_R, int A_C, cuComplex* B, int B_C, cuComplex* Result);
    static void matMultiplication_aHb_mmseIrc(cuComplex* A, int A_R, int A_C, cuComplex* B, int B_C, cuComplex* Result);
    static void matMultiplication_aaHplusb_mmseIrc(cuComplex* A, int A_R, int A_C, cuComplex* Result);
    static void matInverse_mmseIrc(cuComplex* A, int A_D, cuComplex* Result);

    // inverse matrix A using Eigen
    static void matInverseEigen(cuComplex* A, int A_D, cuComplex* Result);

    
    // row-major matrix access
    // multiply matrices A and B
    static void matMultiplication_ab_rm(cuComplex* A, int A_R, int A_C, cuComplex* B, int B_C, cuComplex* Result);
    // multiply matrices A^H and B
    static void matMultiplication_aHb_rm(cuComplex* A, int A_R, int A_C, cuComplex* B, int B_C, cuComplex* Result);
    // multiply matrices A^H and A
    static void matMultiplication_aHa_rm(cuComplex* A, int A_R, int A_C, cuComplex* Result);
    // multiply matrices A and A^H
    static void matMultiplication_aaH_rm(cuComplex* A, int A_R, int A_C, cuComplex* Result);
    // compute AxA^H + B, and store the result in B
    static void matMultiplication_aaHplusb_rm(cuComplex* A, int A_R, int A_C, cuComplex* Result);
    // inverse matrix A 
    // ToFix: Current implemention has precision issue
    static void matInverse_rm(cuComplex* A, int A_D, cuComplex* Result);
    // inverse matrix A using Eigen
    static void matInverseEigen_rm(cuComplex* A, int A_D, cuComplex* Result);

    // compute a condensed row-major matrix of A(:, A_C_st:(A_C_st+A_nCondensedCols)) with contiguous element address, given a row-major sparse matrix A with full size (A_R, A_C)
    static void matCondense_rm(cuComplex* A, int A_R, int A_C, int A_C_st, int A_nCondensedCols, cuComplex* Result);
    // multiply matrices A and B(:, B_C_st:(B_C_st+B_nCondensedCols))
    // bCondensedScratch must hold at least A_C * B_nCondensedCols elements (caller-owned, no heap alloc inside)
    static void matMultiplication_acondensedb_rm(cuComplex* A, int A_R, int A_C, cuComplex* B, int B_C, int B_C_st, int B_nCondensedCols, cuComplex* bCondensedScratch, cuComplex* Result);
    // multiply matrices A^H and B(:, B_C_st:(B_C_st+B_nCondensedCols))
    // bCondensedScratch must hold at least A_R * B_nCondensedCols elements (caller-owned, no heap alloc inside)
    static void matMultiplication_aHcondensedb_rm(cuComplex* A, int A_R, int A_C, cuComplex* B, int B_C, int B_C_st, int B_nCondensedCols, cuComplex* bCondensedScratch, cuComplex* Result);


 private:

 };
 }
