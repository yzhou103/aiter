# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests for discarding a tuned FlyDSL row whose reduce output is too big."""

import unittest

from aiter.moev2.segments.flydsl import flydsl_row_exceeds_route_output

# A FlyDSL stage 2 that reduces per route: its [tokens, topk, model_dim] output is
# addressed with 32 bits.
REDUCE_KERNEL = "flydsl_moe2_afp4_wfp4_bf16_t64x256x256_reduce_bnt2_xcd4"


class TestFlydslRowOversize(unittest.TestCase):
    def test_output_above_the_limit(self):
        # 32768 * 10 * 8192 * 2 bytes = 5 GiB
        self.assertTrue(
            flydsl_row_exceeds_route_output(REDUCE_KERNEL, 32768, 10, 8192, 2)
        )

    def test_output_below_the_limit(self):
        # 16384 * 10 * 8192 * 2 bytes = 2.5 GiB
        self.assertFalse(
            flydsl_row_exceeds_route_output(REDUCE_KERNEL, 16384, 10, 8192, 2)
        )

    def test_limit_is_a_32_bit_byte_count(self):
        # topk * model_dim * 2 = 4096 bytes per token: 2**20 tokens is 4 GiB + 4 KiB
        # past 2**32 - 1, 2**20 - 1 tokens is below it.
        self.assertTrue(
            flydsl_row_exceeds_route_output(REDUCE_KERNEL, 2**20, 1, 2048, 2)
        )
        self.assertFalse(
            flydsl_row_exceeds_route_output(REDUCE_KERNEL, 2**20 - 1, 1, 2048, 2)
        )

    def test_names_that_are_not_a_flydsl_stage2(self):
        for name in ("", "moe_ck2stages_gemm2_256x32x128x128_1x4", "asm_fmoe_1stage"):
            with self.subTest(name=name):
                self.assertFalse(
                    flydsl_row_exceeds_route_output(name, 2**22, 10, 8192, 2)
                )


if __name__ == "__main__":
    unittest.main()
