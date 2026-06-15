import pytest

from embedded_programs.data.addition import carry_bucket, count_carries, spaced_digits


class TestSpacedDigits:
    def test_zero_padded(self):
        assert spaced_digits(42, 5) == ["0", "0", "0", "4", "2"]

    def test_zero_value(self):
        assert spaced_digits(0, 3) == ["0", "0", "0"]

    def test_exact_width(self):
        assert spaced_digits(999, 3) == ["9", "9", "9"]

    def test_single_digit(self):
        assert spaced_digits(7, 1) == ["7"]

    def test_ten_digit(self):
        result = spaced_digits(1234567890, 10)
        assert result == ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]
        assert len(result) == 10


class TestCountCarries:
    def test_no_carry(self):
        assert count_carries(111, 222, 10) == 0

    def test_single_carry(self):
        assert count_carries(5, 5, 10) == 1

    def test_partial_carries(self):
        assert count_carries(55, 55, 10) == 2

    def test_cascading_carry(self):
        assert count_carries(9999999999, 1, 10) == 10

    def test_all_nines(self):
        carries = count_carries(9999999999, 9999999999, 10)
        assert carries == 10

    def test_zero_plus_zero(self):
        assert count_carries(0, 0, 10) == 0


class TestCarryBucket:
    @pytest.mark.parametrize("carries,expected", [
        (0, "0"),
        (1, "1-3"),
        (2, "1-3"),
        (3, "1-3"),
        (4, "4-6"),
        (5, "4-6"),
        (6, "4-6"),
        (7, "7+"),
        (9, "7+"),
    ])
    def test_boundaries(self, carries, expected):
        assert carry_bucket(carries) == expected
