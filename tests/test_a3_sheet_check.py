from io import BytesIO
import unittest

from openpyxl import load_workbook

from src.vision.a3_sheet_check import mock_bytes, verify


class SheetCheck(unittest.TestCase):
    keys = {("week_01", "1_1"), ("week_11", "2_2"), ("week_14", "10_3")}

    def test_round_trip(self):
        self.assertEqual(verify(mock_bytes(self.keys), self.keys), 3)

    def test_reject(self):
        for cell, value in [("A1", "周"), ("A2", "week_15"), ("C2", "=1"), ("D3", "extra")]:
            book = load_workbook(BytesIO(mock_bytes(self.keys)))
            book.active[cell] = value
            buf = BytesIO()
            book.save(buf)
            with self.assertRaises(ValueError):
                verify(buf.getvalue(), self.keys)

    def test_duplicate_missing(self):
        for rows in [list(self.keys)[:-1], [*self.keys, next(iter(self.keys))]]:
            with self.assertRaises(ValueError):
                verify(mock_bytes(rows), self.keys)
