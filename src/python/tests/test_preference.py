"""Analysis of fuzzy preference relations: the example of six weak fuzzy preference relations on four alternatives."""

from __future__ import annotations

import numpy as np
import pytest

import vfc
from vfc.applications.preference import (
    PreferenceRelations,
    aggregated_non_dominated_set,
    analyze_preferences,
    kuzmin_distances,
    load_preference_matrices,
    load_preference_relations,
    non_dominated_set,
    parse_preference_relations,
    rank_alternatives,
)


def approx_places(expected, places):
    """Equality up to the given number of decimal places."""
    return pytest.approx(expected, abs=0.5 * 10.0**-places)


@pytest.fixture
def six_relations(datasets):
    return load_preference_relations(datasets / "preference_six_relations.csv")


# --- the data ---------------------------------------------------------------------------------------------


def test_dataset_holds_six_reflexive_relations_on_four_alternatives(six_relations):
    assert six_relations.expert_count == 6
    assert six_relations.alternative_count == 4
    assert six_relations.expert_names == ("R1", "R2", "R3", "R4", "R5", "R6")
    assert six_relations.alternative_names == ("a1", "a2", "a3", "a4")
    assert all(six_relations.is_reflexive(expert) for expert in range(6))
    # Two cells of the book table (rows are the first argument): R1(a2, a4) = 0.6, R5(a1, a2) = 0.5.
    assert six_relations.relations[0, 1, 3] == 0.6
    assert six_relations.relations[4, 0, 1] == 0.5


def test_kuzmin_distances_reproduce_table_4_7(six_relations):
    distances = kuzmin_distances(six_relations)
    printed = np.array(
        [
            [0.0, 1.2, 0.6, 2.5, 2.9, 2.3],
            [1.2, 0.0, 0.6, 2.5, 2.9, 2.3],
            [0.6, 0.6, 0.0, 2.3, 2.7, 2.1],
            [2.5, 2.5, 2.3, 0.0, 1.2, 0.6],
            [2.9, 2.9, 2.7, 1.2, 0.0, 1.8],
            [2.3, 2.3, 2.1, 0.6, 1.8, 0.0],
        ]
    )
    assert distances == pytest.approx(printed, abs=1e-9)


def test_tolerance_is_the_complement_of_the_distances_divided_by_2_9(six_relations):
    tolerance = analyze_preferences(six_relations).tolerance
    assert tolerance[0, 2] == approx_places(0.7931, 4)  # 1 - 0.6 / 2.9
    assert tolerance[0, 1] == approx_places(0.5862, 4)  # 1 - 1.2 / 2.9
    assert tolerance[0, 4] == approx_places(0.0, 12)  # the largest distance
    for row in range(6):
        assert tolerance[row, row] == 1.0


def test_dpafc_finds_the_two_clusters_of_fig_4_6_with_typical_points_r1_and_r4(six_relations):
    result = analyze_preferences(six_relations)
    allotment = result.allotment

    assert allotment.cluster_count == 2
    assert result.typical_relations == (0, 3)
    assert sorted(allotment.clusters[0]) == [0, 1, 2]
    assert sorted(allotment.clusters[1]) == [3, 4, 5]

    # Fig. 4.6: memberships 1, 0.5862, 0.7931 in each cluster.
    assert allotment.membership[0, 0] == approx_places(1.0, 4)
    assert allotment.membership[1, 0] == approx_places(0.5862, 4)
    assert allotment.membership[2, 0] == approx_places(0.7931, 4)
    assert allotment.membership[3, 1] == approx_places(1.0, 4)
    assert allotment.membership[4, 1] == approx_places(0.5862, 4)
    assert allotment.membership[5, 1] == approx_places(0.7931, 4)

    # Within the second cluster the memberships are ordered R4 > R6 > R5 (book).
    assert allotment.membership[3, 1] > allotment.membership[5, 1]
    assert allotment.membership[5, 1] > allotment.membership[4, 1]


def test_dpafc_stops_at_the_recomputed_level(six_relations):
    # The book prints no threshold for this example. The recomputation made for the book scans the levels
    # 0.069, 0.1379, 0.2069 (each skipped: one neighbourhood covers all relations) and stops at
    # 0.2759 = 1 - 2.1 / 2.9; the allotment stays valid up to 0.5862.
    allotment = analyze_preferences(six_relations).allotment
    assert allotment.alpha == approx_places(0.2759, 4)


def test_dpafc_reports_the_tie_between_r1_and_r2(six_relations):
    # Book: R1 and R2 have equal distances to all other relations, so the centres R1 and R2 give the same
    # value of F1; the monograph takes R1, the first in the order of the relations.
    result = analyze_preferences(six_relations)
    assert result.allotment_tie is not None
    assert "the clusters are the same" in result.allotment_tie
    assert result.typical_relations[0] == 0


def test_fuzziness_indices_reproduce_table_4_9(six_relations):
    indices = analyze_preferences(six_relations).fuzziness_indices
    # Printed l(R1) = 0.4250; the book's footnote gives 0.4375 recomputed from the printed R1.
    assert indices[0] == approx_places(0.4375, 4)
    assert indices[1] == approx_places(0.4625, 4)
    assert indices[2] == approx_places(0.4875, 4)
    assert indices[3] == approx_places(0.5000, 4)
    assert indices[4] == approx_places(0.4750, 4)
    assert indices[5] == approx_places(0.5750, 4)
    # l(R5) < l(R4) < l(R6) within the second cluster (book).
    assert indices[4] < indices[3] < indices[5]


def test_selection_takes_r1_and_designates_a3_with_degree_0_8(six_relations):
    result = analyze_preferences(six_relations)
    assert result.selected_relations == (0,)
    printed = [0.5, 0.6, 0.8, 0.5]
    for alternative in range(4):
        assert result.non_dominated[alternative] == approx_places(printed[alternative], 9)
    assert result.best_alternatives == (2,)
    assert result.acceptance_degree == approx_places(0.8, 9)
    assert result.ranking[0] == 2
    assert result.ranking == (2, 1, 0, 3)  # 0.8, 0.6, then 0.5 and 0.5 in the order of the alternatives


def test_non_dominated_sets_reproduce_table_4_8(six_relations):
    printed = np.array(  # [alternative, relation]
        [
            [0.5, 0.5, 0.6, 0.8, 1.0, 0.7],
            [0.6, 0.6, 0.7, 0.8, 0.6, 0.9],
            [0.8, 0.8, 0.7, 1.0, 0.8, 1.0],
            [0.5, 0.5, 0.4, 0.8, 0.6, 0.9],
        ]
    )
    for expert in range(6):
        non_dominated = non_dominated_set(six_relations.relation(expert))
        for alternative in range(4):
            assert non_dominated[alternative] == approx_places(printed[alternative, expert], 9)


def test_best_alternatives_of_the_individual_relations_are_as_the_book_states(six_relations):
    # a3 is best for R1, R2, R4, R6; a1 for R5; a2 and a3 tie for R3.
    expected = [(2,), (2,), (1, 2), (2,), (0,), (2,)]
    for expert in range(6):
        analysis = analyze_preferences(six_relations.select([expert]))
        assert analysis.best_alternatives == expected[expert]


def test_aggregation_of_all_six_relations_reproduces_the_comparison_set(six_relations):
    # Orlovsky's method on all six relations with equal weights 1/6:
    # {(a1, 0.73), (a2, 0.83), (a3, 0.97), (a4, 0.67)}, printed to two decimals.
    aggregated = aggregated_non_dominated_set(six_relations.relations)
    printed = [0.73, 0.83, 0.97, 0.67]
    for alternative in range(4):
        assert aggregated[alternative] == pytest.approx(printed[alternative], abs=0.005)
    assert [alternative for alternative in range(4) if aggregated[alternative] == aggregated.max()] == [2]


def test_aggregation_of_one_relation_is_its_non_dominated_set(six_relations):
    relation = six_relations.relation(3)
    assert np.array_equal(non_dominated_set(relation), aggregated_non_dominated_set([relation]))


def test_analysis_is_deterministic(six_relations, datasets):
    first = analyze_preferences(six_relations)
    second = analyze_preferences(load_preference_relations(datasets / "preference_six_relations.csv"))
    assert first.typical_relations == second.typical_relations
    assert np.array_equal(first.non_dominated, second.non_dominated)
    assert first.allotment.alpha == second.allotment.alpha


def test_csv_round_trips_and_accepts_rows_in_any_order(six_relations):
    again = parse_preference_relations(six_relations.to_csv())
    assert again.expert_names == six_relations.expert_names
    assert again.alternative_names == six_relations.alternative_names
    for expert in range(6):
        assert np.array_equal(six_relations.relation(expert), again.relation(expert))

    shuffled = parse_preference_relations("expert;alternative;x;y\nB;y;0,4;1\nA;x;1;0,3\nB;x;1;0,2\nA;y;0,7;1\n")
    assert shuffled.expert_names == ("B", "A")
    assert shuffled.relations[0, 1, 0] == 0.4
    assert shuffled.relations[1, 0, 1] == 0.3


@pytest.mark.parametrize(
    "text",
    [
        "expert,alternative,x,y\nA,x,1,0.3\n",  # row for y missing
        "expert,alternative,x,y\nA,x,1,1.3\nA,y,0,1\n",  # outside [0, 1]
        "expert,alternative,x,y\nA,z,1,0\nA,y,0,1\n",  # unknown alternative
        "expert,alternative,x,y\nA,x,1,0\nA,x,0,1\n",  # repeated row
    ],
)
def test_csv_rejects_malformed_files(text):
    with pytest.raises(ValueError):
        parse_preference_relations(text)


def test_matrix_files_one_file_per_expert(six_relations, tmp_path):
    paths = []
    for expert in range(six_relations.expert_count):
        lines = ["alternative," + ",".join(six_relations.alternative_names)]
        for row in range(4):
            values = ",".join(repr(float(value)) for value in six_relations.relations[expert, row])
            lines.append(f"{six_relations.alternative_names[row]},{values}")
        path = tmp_path / f"{six_relations.expert_names[expert]}.csv"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        paths.append(path)

    loaded = load_preference_matrices(paths)
    assert loaded.expert_names == six_relations.expert_names
    assert loaded.alternative_names == six_relations.alternative_names
    assert analyze_preferences(loaded).typical_relations == (0, 3)


# --- arguments --------------------------------------------------------------------------------------------


def test_relations_validate_their_arguments_and_keep_their_own_copy():
    matrix = np.array([[[1.0, 0.2], [0.3, 1.0]]])
    relations = PreferenceRelations(matrix)
    matrix[0, 0, 1] = 0.9
    assert relations.relations[0, 0, 1] == 0.2
    assert relations.expert_names == ("R1",)
    assert relations.alternative_names == ("a1", "a2")

    with pytest.raises(ValueError):
        PreferenceRelations(np.array([[[1.0, 1.5], [0.3, 1.0]]]))
    with pytest.raises(ValueError):
        PreferenceRelations(np.zeros((1, 2, 3)))
    with pytest.raises(ValueError):
        PreferenceRelations(matrix, expert_names=("A", "B"))
    with pytest.raises(ValueError):
        PreferenceRelations(matrix, alternative_names=("x",))


def test_aggregation_with_weights_and_ranking_tolerance(six_relations):
    weighted = aggregated_non_dominated_set(six_relations.relations[[0, 3]], weights=[0.5, 0.5])
    assert np.array_equal(weighted, aggregated_non_dominated_set(six_relations.relations[[0, 3]]))
    with pytest.raises(ValueError):
        aggregated_non_dominated_set(six_relations.relations[[0, 3]], weights=[0.5, 0.6])
    with pytest.raises(ValueError):
        aggregated_non_dominated_set(six_relations.relations[[0, 3]], weights=[1.0])
    assert rank_alternatives([0.5, 0.5 + 1e-13, 0.9]) == (2, 0, 1)
    assert rank_alternatives([0.5, 0.6, 0.9], tolerance=0.2) == (2, 0, 1)


def test_a_custom_clusterer_is_used(six_relations):
    calls = []

    def recording_clusterer(tolerance):
        calls.append(tolerance.shape)
        return vfc.dpafc(tolerance)

    result = analyze_preferences(six_relations, clusterer=recording_clusterer)
    assert calls == [(6, 6)]
    assert result.typical_relations == (0, 3)

    without_allotment = analyze_preferences(six_relations, clusterer=lambda tolerance: vfc.Ranking())
    assert without_allotment.allotment is None
    assert without_allotment.typical_relations == (0, 1, 2, 3, 4, 5)
    assert without_allotment.selected_relations == (0,)


def test_analysis_rejects_a_negative_tie_tolerance(six_relations):
    with pytest.raises(ValueError):
        analyze_preferences(six_relations, tie_tolerance=-1.0)
