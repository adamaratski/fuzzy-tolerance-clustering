"""Reading delimited text: tables, attribute data with labels, tolerance matrices, level snapping."""

import numpy as np
import pytest

import vfc
from vfc.io import load_data, load_tolerance, parse_data, parse_table, parse_tolerance

# --- tables ----------------------------------------------------------------------------------------


def test_comma_separated_table_with_header_is_read_into_cells():
    table = parse_table("length,width\n5.1,3.5\n4.9,3.0\n")

    assert table.separator == ","
    assert table.header == ("length", "width")
    assert len(table.rows) == 2
    assert table.number(1, 1) == 3.0


def test_semicolon_separator_accepts_decimal_comma():
    table = parse_table("a;b\n1,5;2,25\n3;4\n")

    assert table.separator == ";"
    assert table.number(0, 0) == 1.5
    assert table.number(0, 1) == 2.25


def test_tab_separator_is_detected():
    table = parse_table("1\t2\t3\n4\t5\t6\n")

    assert table.separator == "\t"
    assert table.header is None
    assert table.number(1, 2) == 6.0


def test_quoted_fields_keep_separators_and_quotes():
    table = parse_table('name,value\n"Smith, John",1\n"say ""hi""",2\n')

    assert table.rows[0][0] == "Smith, John"
    assert table.rows[1][0] == 'say "hi"'


def test_without_header_the_first_row_is_data():
    table = parse_table("setosa,5.1,3.5\nvirginica,6.3,3.3\n")

    assert table.header is None
    assert len(table.rows) == 2


def test_trailing_separator_does_not_add_a_column():
    table = parse_table("1,2,\n3,4,\n")

    assert table.column_count == 2


def test_ragged_row_is_an_error():
    with pytest.raises(ValueError, match="line 2"):
        parse_table("1,2,3\n4,5\n", "ragged.csv")


def test_empty_text_is_an_error():
    with pytest.raises(ValueError):
        parse_table("\n\n")


@pytest.mark.parametrize("marker", ["?", "NA", "NaN", ""])
def test_missing_value_is_reported_with_its_position(marker):
    table = parse_table(f"a,b\n1,2\n3,{marker}\n5,6\n", "data.csv")

    with pytest.raises(ValueError, match="missing value at line 3") as error:
        table.number(1, 1)
    assert "b" in str(error.value)


# --- attribute data --------------------------------------------------------------------------------


def test_text_label_column_is_separated_from_attributes():
    dataset = parse_data("sl,sw,species\n5.1,3.5,setosa\n4.9,3.0,setosa\n6.3,3.3,virginica\n", "test.csv")

    assert dataset.values.shape[1] == 2
    assert dataset.feature_names == ("sl", "sw")
    assert dataset.class_names == ("setosa", "virginica")
    assert list(dataset.labels) == [0, 0, 1]


def test_numeric_label_column_is_recognised_by_its_header():
    dataset = parse_data("class,a,b\n1,0.5,0.7\n2,0.1,0.2\n1,0.6,0.8\n", "test.csv")

    assert dataset.values.shape[1] == 2
    assert list(dataset.labels) == [0, 1, 0]


@pytest.mark.parametrize("label_header", ["class", "group", "variety"])
def test_a_numeric_label_column_is_read_from_a_file(tmp_path, label_header):
    path = tmp_path / "labelled.csv"
    path.write_text(f"x,y,{label_header}\n1,2,1\n1.5,2.5,1\n8,9,2\n", encoding="utf-8")

    dataset = load_data(path)

    assert dataset.has_labels
    assert dataset.values.shape[1] == 2  # the label column is not an attribute
    assert len(dataset.class_names) == 2
    assert list(dataset.labels) == [0, 0, 1]


def test_column_of_object_names_is_neither_attribute_nor_label():
    dataset = parse_data("name,a,b\nfirst,1,2\nsecond,3,4\nthird,5,6\n", "test.csv")

    assert not dataset.has_labels
    assert dataset.values.shape[1] == 2
    assert dataset.feature_names == ("a", "b")


def test_label_in_the_first_column_without_header_keeps_every_row():
    dataset = parse_data("setosa,5.1,3.5\nsetosa,4.9,3.0\nvirginica,6.3,3.3\n", "test.csv")

    assert dataset.values.shape[0] == 3
    assert dataset.feature_names == ("x1", "x2")
    assert len(dataset.class_names) == 2


def test_header_only_is_an_error():
    with pytest.raises(ValueError, match="no data rows"):
        parse_data("a,b,c\n", "test.csv")


def test_missing_attribute_value_is_an_error():
    with pytest.raises(ValueError, match="missing value"):
        parse_data("a,b\n1,2\n?,4\n5,6\n", "test.csv")


def test_malformed_number_in_an_attribute_is_an_error_not_a_label():
    with pytest.raises(ValueError, match="'x6'"):
        parse_data("a,b\n1,2\n3,4\n5,x6\n7,8\n", "test.csv")


def test_semicolon_file_with_decimal_commas_gives_the_same_numbers():
    comma = parse_data("a,b\n1.5,2.5\n3.5,4.5\n", "test.csv")
    semicolon = parse_data("a;b\n1,5;2,5\n3,5;4,5\n", "test.csv")

    assert np.array_equal(comma.values, semicolon.values)


# --- tolerance matrices ----------------------------------------------------------------------------


def test_plain_matrix_is_loaded():
    matrix = parse_tolerance("1,0.8,0.3\n0.8,1,0.5\n0.3,0.5,1\n")

    assert matrix.shape == (3, 3)
    assert matrix[0, 1] == 0.8
    assert matrix[2, 1] == 0.5


def test_matrix_is_read_from_a_file(tmp_path):
    text = "1,0.8,0.3\n0.8,1,0.5\n0.3,0.5,1\n"
    path = tmp_path / "matrix.csv"
    path.write_text(text, encoding="utf-8")

    assert np.array_equal(load_tolerance(path), parse_tolerance(text))


def test_header_and_row_names_are_skipped():
    matrix = parse_tolerance("object,a,b,c\na,1,0.8,0.3\nb,0.8,1,0.5\nc,0.3,0.5,1\n")

    assert matrix.shape == (3, 3)
    assert matrix[0, 2] == 0.3


def test_matrix_that_is_not_square_is_an_error():
    with pytest.raises(ValueError, match="square"):
        parse_tolerance("1,0.8,0.3\n0.8,1,0.5\n")


def test_matrix_that_is_not_symmetric_is_an_error():
    with pytest.raises(ValueError, match="not symmetric"):
        parse_tolerance("1,0.8,0.3\n0.7,1,0.5\n0.3,0.5,1\n")


def test_value_outside_the_unit_interval_is_an_error():
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        parse_tolerance("1,3.2\n3.2,1\n")


# --- level snapping --------------------------------------------------------------------------------


def test_values_that_differ_by_rounding_noise_become_one_level(make_tolerance):
    matrix = make_tolerance(
        4,
        {
            (0, 1): 0.7,
            (0, 2): 0.7 + 2e-16,
            (1, 2): 0.7 - 3e-15,
            (0, 3): 0.2,
            (1, 3): 0.4,
            (2, 3): 0.4 + 1e-9,  # a real difference
        },
    )
    distinct_before = len(np.unique(matrix[np.triu_indices(4, 1)]))

    snapped = vfc.snap_levels(matrix)

    distinct_after = len(np.unique(snapped[np.triu_indices(4, 1)]))
    assert distinct_before - distinct_after == 2
    assert snapped[0, 1] == snapped[0, 2]
    assert snapped[0, 1] == snapped[1, 2]
    assert snapped[1, 3] != snapped[2, 3]
    assert len(vfc.alpha_levels(snapped)) == 4
    assert np.array_equal(snapped, snapped.T)  # symmetry is preserved


def test_snapping_a_clean_matrix_leaves_it_untouched(make_tolerance):
    matrix = make_tolerance(3, {(0, 1): 0.9, (0, 2): 0.5, (1, 2): 0.6})

    assert np.array_equal(vfc.snap_levels(matrix), matrix)


def test_points_at_equal_distances_give_one_level_per_distance():
    # A regular grid: many pairs are at exactly the same distance, but the sums of squares
    # are accumulated from different coordinates.
    indices = np.arange(9)
    data = np.column_stack([0.1 * (indices % 3) + 0.3, 0.7 * (indices // 3) + 0.1])

    levels = vfc.alpha_levels(vfc.build_tolerance(data, distance="euclidean", normalization="minmax"))

    gaps = levels[:-1] - levels[1:]
    assert np.all(gaps > 1e-9), "levels that differ by rounding noise only were not merged"
