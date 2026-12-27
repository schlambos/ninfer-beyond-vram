#!/usr/bin/env python3
"""Offline check of the layer-dump comparison: python3 tools/hy4_t6/test_first_divergence.py"""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import first_divergence as fd

HEADER = struct.Struct("<4sIIII")


def write(directory, tag, layer, data, kind):
    rows, cols = data.shape
    path = Path(directory) / f"{tag}.{layer}.bin"
    path.write_bytes(HEADER.pack(b"T6L", layer, rows, cols, kind)
                     + np.asarray(data, dtype={0: "<f4", 1: "<i4", 2: "<u8"}[kind]).tobytes())
    return path


class FirstDivergenceTest(unittest.TestCase):
    def setUp(self):
        self.ref = Path(tempfile.mkdtemp(prefix="fd-ref-"))
        self.cand = Path(tempfile.mkdtemp(prefix="fd-cand-"))

    def dumps(self, mutate=None):
        for layer in range(3):
            ids = np.arange(16, dtype=np.int32).reshape(1, 16) + layer
            wt = np.linspace(0.1, 0.9, 16, dtype=np.float32).reshape(1, 16)
            lat = np.arange(8, dtype=np.float32).reshape(1, 8) + layer
            write(self.ref, "exp_ids", layer, ids, 1)
            write(self.ref, "exp_wt", layer, wt, 0)
            write(self.ref, "moe_lat", layer, lat, 0)
            if mutate:
                ids, wt, lat = mutate(layer, ids, wt, lat)
            write(self.cand, "exp_ids", layer, ids, 1)
            write(self.cand, "exp_wt", layer, wt, 0)
            write(self.cand, "moe_lat", layer, lat, 0)

    def test_identical_dumps_are_exact(self):
        self.dumps()
        out = fd.compare(self.ref, self.cand)
        self.assertTrue(out["exact"])
        self.assertIsNone(out["first_divergence"])

    def test_an_id_difference_is_located(self):
        def mutate(layer, ids, wt, lat):
            if layer == 2:
                ids = ids.copy()
                ids[0, 5] = 511
            return ids, wt, lat
        self.dumps(mutate)
        out = fd.compare(self.ref, self.cand)
        self.assertFalse(out["exact"])
        first = out["first_divergence"]
        self.assertEqual(first["tag"], "exp_ids")
        self.assertEqual(first["layer"], 2)
        self.assertEqual(first["rows_differing"], 1)
        self.assertEqual(first["first_column"], 5)

    def test_a_one_ulp_difference_is_measured(self):
        def mutate(layer, ids, wt, lat):
            if layer == 1:
                lat = lat.copy()
                lat[0, 3] = np.nextafter(lat[0, 3], np.float32(1e9))
            return ids, wt, lat
        self.dumps(mutate)
        out = fd.compare(self.ref, self.cand)
        first = out["first_divergence"]
        self.assertEqual(first["tag"], "moe_lat")
        self.assertEqual(first["layer"], 1)
        self.assertEqual(first["max_ulp"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
