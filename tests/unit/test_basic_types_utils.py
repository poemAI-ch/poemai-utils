from decimal import Decimal

from poemai_utils.basic_types_utils import (
    replace_decimal_with_number,
    replace_decimal_with_string,
    replace_floats_with_decimal,
)


def test_replace_decimal_with_number_preserves_numeric_and_text_contracts():
    original = {
        "count": Decimal("2.0"),
        "large_integer": Decimal("9007199254740993"),
        "nested": [Decimal("-12.5"), {"zero": Decimal("0"), "value": Decimal("0.125")}],
        "unchanged": ["007", "12.5", True, False, None, 3, 1.25],
    }
    result = replace_decimal_with_number(original)
    assert result == {
        "count": 2,
        "large_integer": 9007199254740993,
        "nested": [-12.5, {"zero": 0, "value": 0.125}],
        "unchanged": ["007", "12.5", True, False, None, 3, 1.25],
    }
    assert type(result["count"]) is int
    assert type(result["nested"][0]) is float
    assert type(result["nested"][1]["zero"]) is int
    assert isinstance(original["count"], Decimal)
    assert replace_decimal_with_number(Decimal("-3")) == -3
    assert replace_decimal_with_number(Decimal("1.5")) == 1.5


def test_replace_decimal_with_string_keeps_existing_string_contract():
    assert replace_decimal_with_string(
        {"values": [Decimal("2.0"), {"fraction": Decimal("-12.5")}], "id": "007"}
    ) == {"values": ["2.0", {"fraction": "-12.5"}], "id": "007"}


def test_replace_floats_with_decimal():

    nested_dict = {
        "key1": 1.5,
        "subdict": {
            "key2": 2.5,
            "subsubdict": {
                "key3": 3.5,
                "list": [4.5, 5.5],
            },
        },
        "list": [6.5, 7.5],
        "key4": "string",
        "key5": None,
        "key6": Decimal(99.99),
    }
    expected_result = {
        "key1": Decimal("1.5"),
        "subdict": {
            "key2": Decimal("2.5"),
            "subsubdict": {
                "key3": Decimal("3.5"),
                "list": [Decimal("4.5"), Decimal("5.5")],
            },
        },
        "list": [Decimal("6.5"), Decimal("7.5")],
        "key4": "string",
        "key5": None,
        "key6": Decimal(99.99),
    }
    result = replace_floats_with_decimal(nested_dict)
    assert result == expected_result, f"Expected {expected_result}, but got {result}"
