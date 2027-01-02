"""Unit tests for figure handling (figures.py). No PDFs or models needed.

Cases come from the milestone 3 figure survey of JANUVIA, JARDIANCE, MOUNJARO and LANTUS.
"""
from pharmalens.figures import (Figure, chunk_text, citing_sentences, crop_name, describe,
                                drop_false_drawings, find_caption, is_frame, overlap)
from pharmalens.parse import Section

PAGE_WIDTH = 612


# ------------------------------------------------------------ captions

def test_caption_above_the_figure_with_its_wrapped_line():
    above = ["In the study, A1C fell in all groups.",
             "Figure 1: Mean Change from Baseline for A1C (%) over 24 Weeks with",
             "Sitagliptin and Metformin, Alone and in Combination"]
    assert find_caption(above, []) == ("Figure 1: Mean Change from Baseline for A1C (%) over 24 Weeks with "
                                       "Sitagliptin and Metformin, Alone and in Combination")


def test_caption_at_the_foot_of_the_previous_page():
    # JARDIANCE p34: the chart starts the page; "Figure 8 ..." ends page 33.
    tail = ["was 0.70 (95% CI 0.58, 0.85).", "Figure 8 Mean Number of Events for Hospitalization",
            "for Heart Failure (EMPEROR-Reduced)"]
    assert find_caption([], tail) == "Figure 8 Mean Number of Events for Hospitalization for Heart Failure " \
                                     "(EMPEROR-Reduced)"


def test_caption_below_belongs_to_the_next_figure_by_default():
    # JARDIANCE p34: under the Figure 8 chart comes "Figure 9 ..." for the chart on page 35.
    below = ["The results were consistent across subgroups (see Figure 9).",
             "Figure 9 Treatment Effects for the Primary Composite Endpoint"]
    assert find_caption([], [], below) == ""
    assert find_caption([], [], below, caption_below=True).startswith("Figure 9 Treatment Effects")


def test_a_reference_in_a_sentence_is_not_a_caption():
    assert find_caption(["The results were consistent across subgroups (see Figure 9)."], []) == ""
    assert find_caption(["(Table 8, Figure 1). Mean reductions from baseline in A1C were"], []) == ""


def test_stray_characters_before_the_caption_are_dropped():
    assert find_caption([")] Figure 3: Kaplan-Meier Curve"], []) == "Figure 3: Kaplan-Meier Curve"


def test_only_the_last_lines_above_are_searched():
    above = ["Figure 2: Old caption", "line", "line", "line", "line"]
    assert find_caption(above, []) == ""


def test_the_nearest_caption_wins():
    above = ["Figure 4: Earlier figure", "text", "Figure 5: This figure"]
    assert find_caption(above, []) == "Figure 5: This figure"


def test_figure_number():
    assert Figure(1, (0, 0, 1, 1), "image", caption="Figure 12 Treatment Effects").number == "12"
    assert Figure(1, (0, 0, 1, 1), "image", caption="Figure 3: Kaplan-Meier").number == "3"
    assert Figure(1, (0, 0, 1, 1), "image").number == ""


# ------------------------------------------------------------ citing sentences

BODY = ("Initial therapy with JANUVIA and metformin improved A1C compared to placebo (Table 8, Figure 1). "
        "Mean reductions were greater with higher baseline A1C. "
        "The results were consistent across subgroups (see Figure 10). "
        "Figure 1: Mean Change from Baseline for A1C (%) over 24 Weeks.")


def test_citing_sentences_find_the_figure_number_exactly():
    assert citing_sentences("1", BODY) == [
        "Initial therapy with JANUVIA and metformin improved A1C compared to placebo (Table 8, Figure 1)."]
    assert citing_sentences("10", BODY) == ["The results were consistent across subgroups (see Figure 10)."]
    assert citing_sentences("2", BODY) == []
    assert citing_sentences("", BODY) == []


def test_a_caption_without_a_full_stop_does_not_swallow_the_next_sentence():
    # JARDIANCE p33-34: Figure 8's caption line, then the sentence citing Figure 9.
    text = ("Figure 8 Time to Event of Hospitalization for Heart Failure (First and Recurrent)\n"
            "The results of the primary composite were generally consistent across the pre-specified\n"
            "subgroups (see Figure 9).\n"
            "Figure 9 Treatment Effects for the Primary Composite Endpoint")
    assert citing_sentences("9", text) == [
        "The results of the primary composite were generally consistent across the pre-specified "
        "subgroups (see Figure 9)."]
    assert citing_sentences("8", text) == []


def test_citing_sentences_are_limited_in_length():
    body = " ".join(f"Sentence {i} cites Figure 3 with some more words to make it long." for i in range(50))
    assert sum(len(s) for s in citing_sentences("3", body, limit=200)) <= 200


def test_chunk_text_prefers_a_model_description():
    fig = Figure(18, (0, 0, 1, 1), "image", caption="Figure 1: A1C over 24 weeks")
    assert chunk_text(fig, ["It fell (Figure 1)."]) == "Figure 1: A1C over 24 weeks\nIt fell (Figure 1)."
    fig.description = "Line chart of six arms; the combination falls to -1.9."
    assert chunk_text(fig, ["It fell (Figure 1)."]) == \
        "Figure 1: A1C over 24 weeks\nLine chart of six arms; the combination falls to -1.9."


# ------------------------------------------------------------ filters

def test_page_wide_drawings_are_frames():
    assert is_frame((29, 28, 583, 762), PAGE_WIDTH)          # 554 pt wide: the survey's page frames
    assert not is_frame((100, 200, 500, 500), PAGE_WIDTH)     # a 400 pt chart


def test_overlap_is_the_share_of_the_first_box():
    assert overlap((0, 0, 10, 10), (0, 0, 10, 5)) == 0.5
    assert overlap((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_table_grids_and_image_borders_are_not_figures():
    grid = Figure(5, (50, 100, 550, 400), "drawing")
    border = Figure(6, (95, 95, 405, 305), "drawing")
    chart = Figure(6, (100, 100, 400, 300), "image")
    plot = Figure(7, (100, 100, 400, 300), "drawing")
    kept = drop_false_drawings([grid, border, chart, plot], {5: [(50, 100, 550, 400)]})
    assert kept == [chart, plot]


# ------------------------------------------------------------ crops and the model hook

def test_crop_names_are_stable():
    assert crop_name(Figure(18, (76.4, 210.9, 516, 532), "image")) == "p18_y210_x76.png"


def test_describe_is_off_without_a_model():
    assert describe(None, "Figure 1", enabled=False) == ""


def test_figure_keeps_its_section():
    sec = Section("Full Prescribing Information > 14 CLINICAL STUDIES", "Full Prescribing Information", "14", "14")
    assert Figure(20, (0, 0, 1, 1), "image", section=sec).section.top_no == "14"
