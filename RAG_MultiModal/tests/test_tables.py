"""Unit tests for table handling (tables.py). No PDFs needed.

Tables are hand-made cell grids shaped like what PyMuPDF's find_tables() returned
on real labels in the milestone 2 survey (None = a cell covered by a spanning cell).
"""
from pharmalens.parse import Section
from pharmalens.tables import (Table, assign_words, column_labels, find_caption, header_like, header_rows,
                               is_header_piece, join_split_header, merge_continuations, problems, render,
                               row_sentences, short_caption, stacked_cells, strip_shared_prefix,
                               rejected_continues, worth_cropping)

S61 = Section("Full Prescribing Information > 6 ADVERSE REACTIONS > 6.1 Clinical Trials Experience",
              "Full Prescribing Information", "6.1", "6")

# JANUVIA-style adverse reaction table: a spanning label, arm names, then group sizes.
AE = [
    [None, "Number of Patients (%)", None],
    ["", "JANUVIA 100 mg", "Placebo"],
    ["", "N = 443", "N = 363"],
    ["Nasopharyngitis", "23 (5.2)", "12 (3.3)"],
    ["Headache", "9 (5.1)", "7 (3.9)"],
]


def table(rows, page=5, caption="", own=None, section=S61, above=0, below=0) -> Table:
    t = Table(page=page, bbox=(50, 100, 550, 400), rows=rows, caption=caption,
              own_caption=bool(caption) if own is None else own, section=section)
    t.lines_above, t.lines_below = above, below
    return t


# ------------------------------------------------------------ captions

def test_caption_is_the_table_line_above_with_its_wrapped_tail():
    above = ["in patients treated with JANUVIA.", "Table 1: Adverse Reactions Reported in >=5% of",
             "Patients Treated with JANUVIA"]
    cap, rows = find_caption(above, AE)
    assert cap == "Table 1: Adverse Reactions Reported in >=5% of Patients Treated with JANUVIA"
    assert rows is AE


def test_caption_drops_stray_footnote_letters_before_it():
    assert find_caption([")] Table 9: Type 1 Diabetes Mellitus - Adults"], AE)[0] == \
        "Table 9: Type 1 Diabetes Mellitus - Adults"


def test_a_table_reference_in_body_text_is_not_a_caption():
    assert find_caption(["See Table 4 for clinically relevant interactions with JARDIANCE."], AE)[0] == ""


def test_only_the_last_four_lines_are_searched():
    above = ["Table 3: Old caption", "line", "line", "line", "line"]
    assert find_caption(above, AE)[0] == ""


def test_caption_in_the_first_row_is_taken_and_the_row_dropped():
    rows = [["Table 2: Hypoglycemia", None, None]] + AE[1:]
    cap, rest = find_caption([], rows)
    assert cap == "Table 2: Hypoglycemia"
    assert rest == AE[1:]


# ------------------------------------------------------------ merging across pages

def test_header_only_piece_is_joined_to_its_continuation():
    # MOUNJARO Table 1: the header row on page 10, the body on page 11.
    head = table([["Adverse Reaction", "Placebo", "MOUNJARO 5 mg"]], page=10, caption="Table 1: AEs")
    body = table([["Nausea", "4", "12"], ["Diarrhea", "9", "12"]], page=11)
    merged = merge_continuations([head, body])
    assert len(merged) == 1
    assert merged[0].caption == "Table 1: AEs"
    assert len(merged[0].rows) == 3
    assert [p for p, _ in merged[0].areas] == [10, 11]


def test_repeated_header_row_is_dropped_when_merging():
    a = table(AE, page=5, caption="Table 1")
    b = table([AE[0], ["Back pain", "1", "2"]], page=6)
    assert len(merge_continuations([a, b])[0].rows) == len(AE) + 1


def test_caption_at_the_bottom_of_a_page_starts_a_new_table_on_the_next():
    # LANTUS: Table 2 ends on page 7, then "Table 3: ... in a 5-Year Trial" starts at the
    # bottom of page 7, and its last line and its table are on page 8.
    t2 = table(AE, page=7, caption="Table 2: AEs in 1-year studies", below=1)
    t2.text_below = ["Table 3: Adverse Reactions Occurring >=5% in a 5-Year Trial"]
    t3 = table(AE, page=8, above=1)
    t3.text_above = ["of Adults with Type 2 Diabetes"]
    merged = merge_continuations([t2, t3])
    assert len(merged) == 2
    assert merged[1].caption == ("Table 3: Adverse Reactions Occurring >=5% in a 5-Year Trial "
                                 "of Adults with Type 2 Diabetes")


def test_tables_with_their_own_caption_are_not_merged():
    a = table(AE, page=5, caption="Table 1")
    b = table(AE, page=6, caption="Table 2")
    assert len(merge_continuations([a, b])) == 2


def test_tables_are_not_merged_across_text_columns_sections_or_pages():
    a = table(AE, page=5, caption="Table 1")
    assert len(merge_continuations([a, table(AE, page=6, above=8)])) == 2              # text in between
    assert len(merge_continuations([a, table([r[:2] for r in AE], page=6)])) == 2      # other columns
    assert len(merge_continuations([a, table(AE, page=7)])) == 2                       # page skipped
    other = Section("Full Prescribing Information > 14 CLINICAL STUDIES", "Full Prescribing Information",
                    "14", "14")
    assert len(merge_continuations([a, table(AE, page=6, section=other)])) == 2


# ------------------------------------------------------------ header split from its body
# JANUVIA Table 8: the header sits alone at the foot of page 17, detected with 4 columns
# instead of 7; the body starts page 18, whose first row is the header's wrapped tail.

T8_COLS = [[41, 150], [150, 210], [210, 270], [270, 330], [330, 390], [390, 460], [460, 530]]
T8_HEAD_PIECE = [["Placebo", "Sitagliptin (JANUVIA) Metformin Metformin 100 mg HCl HCl QD 500 mg 1000 mg bid bid",
                  "Sitagliptin 50 mg bid + Metformin HCl", "Sitagliptin 50 mg bid + Metformin HCl"]]
T8_BODY = [["", "", "", "bid", "bid", "500 mg bid", "1000 mg bid"],
           ["A1C (%)", "N = 165", "N = 175", "N = 178", "N = 177", "N = 183", "N = 178"],
           ["Baseline (mean)", "8.7", "8.9", "8.9", "8.7", "8.8", "8.8"],
           ["Change from baseline", "0.2", "-0.7", "-0.8", "-1.1", "-1.4", "-1.9"]]


def W(text, x0, x1, y):
    """A word as PyMuPDF gives it: (x0, y0, x1, y1, text)."""
    return (x0, y, x1, y + 8, text)


def t8_words():
    p17 = [W("Placebo", 155, 200, 730),
           W("Sitagliptin", 215, 265, 700), W("(JANUVIA)", 215, 265, 712),
           W("100", 222, 236, 724), W("mg", 240, 252, 724), W("QD", 232, 246, 736)]
    for x in (272, 332):                                   # the two Metformin columns
        dose = "500" if x == 272 else "1000"
        p17 += [W("Metformin", x, x + 52, 712), W("HCl", x + 15, x + 30, 724),
                W(dose, x + 5, x + 25, 736), W("mg", x + 28, x + 40, 736), W("bid", x + 18, x + 32, 748)]
    for x in (395, 465):                                   # the two combination columns
        p17 += [W("Sitagliptin", x, x + 55, 700), W("50", x + 5, x + 15, 712), W("mg", x + 18, x + 30, 712),
                W("bid", x + 33, x + 45, 712), W("+", x + 25, x + 30, 724),
                W("Metformin", x, x + 55, 736), W("HCl", x + 20, x + 35, 748)]
    top18 = 10_024                                         # next page: after everything on page 17
    p18 = [W("bid", 290, 304, top18), W("bid", 350, 364, top18),
           W("500", 400, 415, top18), W("mg", 418, 430, top18), W("bid", 433, 445, top18),
           W("1000", 470, 490, top18), W("mg", 493, 505, top18), W("bid", 480, 494, top18 + 12)]
    return p17 + p18


T8_HEADER = ["", "Placebo", "Sitagliptin (JANUVIA) 100 mg QD", "Metformin HCl 500 mg bid",
             "Metformin HCl 1000 mg bid", "Sitagliptin 50 mg bid + Metformin HCl 500 mg bid",
             "Sitagliptin 50 mg bid + Metformin HCl 1000 mg bid"]


def test_header_is_rebuilt_from_word_positions_over_the_body_columns():
    assert assign_words(t8_words(), T8_COLS) == T8_HEADER


def test_a_word_between_columns_goes_to_the_nearest_one():
    assert assign_words([W("Placebo", 212, 240, 0)], [[0, 100], [150, 200], [300, 400]]) == ["", "Placebo", ""]


def test_a_column_without_a_known_position_stays_empty():
    assert assign_words([W("Placebo", 160, 190, 0)], [[0, 100], None, [150, 200]]) == ["", "", "Placebo"]


def test_header_like_rows():
    assert header_like(T8_BODY[0])                         # wrapped header tail
    assert not header_like(T8_BODY[1])                     # group sizes are values
    assert not header_like(T8_BODY[2])                     # numbers, and a row label
    assert not header_like(["", "8.7", "8.9"])


def split_t8():
    head = table(T8_HEAD_PIECE, page=17, caption="Table 8: Glycemic Parameters at Final Visit")
    body = table([list(r) for r in T8_BODY], page=18)
    body.cols = T8_COLS
    return head, body


def test_header_piece_and_its_body_are_joined():
    head, body = split_t8()
    assert is_header_piece(head, body)
    t = join_split_header(head, body, T8_HEADER, drop_first_row=True)
    assert t.rows[0] == T8_HEADER
    assert t.rows[1][0] == "A1C (%)"                       # the wrapped tail row is gone
    assert t.caption == "Table 8: Glycemic Parameters at Final Visit"
    assert t.page == 17
    assert [p for p, _ in t.areas] == [17, 18]             # both pieces are masked from the text
    assert problems(t) == []


def test_rebuilt_table_sentences_name_every_arm():
    head, body = split_t8()
    t = join_split_header(head, body, T8_HEADER, drop_first_row=True)
    [(_, search)] = render(t, 2000)
    assert "Placebo N = 165 0.2; Sitagliptin (JANUVIA) 100 mg QD N = 175 -0.7" in search


def test_not_a_header_piece():
    head, body = split_t8()
    numbers = table([["Total", "12", "15", "9"]], page=17, caption="Table 7")
    assert not is_header_piece(numbers, body)              # values: a short table of its own
    captioned = table([list(r) for r in T8_BODY], page=18, caption="Table 9: Other")
    captioned.cols = T8_COLS
    assert not is_header_piece(head, captioned)            # the next table has its own caption
    far = table([list(r) for r in T8_BODY], page=19)
    far.cols = T8_COLS
    assert not is_header_piece(head, far)                  # not the next page
    assert not is_header_piece(table(T8_HEAD_PIECE, page=17, below=8), body)   # text in between


def test_uncaptioned_table_with_fragment_labels_is_rejected():
    # What page 18 looked like before the rebuild: labels "bid", "500 mg bid" only.
    assert any("fragments" in p for p in problems(table([list(r) for r in T8_BODY])))
    # With a caption, dose-only labels are fine (the drug is named in the caption).
    assert not problems(table([list(r) for r in T8_BODY], caption="Table 8: JANUVIA doses"))
    assert not problems(table(AE))


# ------------------------------------------------------------ quality check

def test_good_table_has_no_problems():
    assert problems(table(AE)) == []


def test_stacked_numbers_mean_merged_columns():
    # MOUNJARO Table 5: four arms collapsed into one column.
    rows = [["", "Semaglutide MOUNJARO MOUNJARO MOUNJARO\n1 mg 5 mg 10 mg 15 mg"],
            ["Population (N)", "468\n470\n469\n469"],
            ["Baseline (mean)", "8.3\n8.3\n8.3\n8.3"]]
    assert stacked_cells(rows) == 2
    assert any("merged columns" in p for p in problems(table(rows)))


def test_stacked_numbers_joined_with_spaces_mean_merged_columns():
    # What find_tables().extract() really returns for MOUNJARO Table 5.
    rows = [["Modified Intent-to-Treat (mITT)\nPopulation (N)a", "468 470 469 469"],
            ["Baseline (mean)", "8.3 8.3 8.3 8.3"],
            ["Headache", "23 (5.2)"]]
    assert stacked_cells(rows) == 2


def test_two_group_sizes_in_one_cell_mean_merged_columns():
    # JARDIANCE hypoglycemia table: two arms in one header cell.
    assert stacked_cells([["JARDIANCE 10 JARDIANCE 25\nmg (n=224) mg (n=223)"]]) == 1


def test_wrapped_values_are_not_mistaken_for_stacked_ones():
    rows = [["Difference from placebo", "-0.7 (-0.9, -\n0.6)\nb", "-0.9 (-1.0, -\n0.7)"],
            ["N", "N = 364\n\u2020", "23\n(5.2)"],
            ["Per-protocol", "53/374\n(14.2%)", "-7.0% to\n+3.1%"]]   # LANTUS Table 13: n/N and a CI range
    assert stacked_cells(rows) == 0


def test_rejected_table_with_merged_columns_is_worth_cropping():
    rows = [["Modified Intent-to-Treat (mITT)\nPopulation (N)a", "468 470 469 469"],
            ["Baseline (mean)", "8.3 8.3 8.3 8.3"],
            ["Change at Week 40", "-1.9 -2.0 -2.2 -2.3"]]
    t = table(rows, caption="Table 5: Results at Week 40")
    assert worth_cropping(t, problems(t))


def test_headerless_continuation_is_worth_cropping():
    assert worth_cropping(table(AE), ["no caption and the column labels are fragments (header probably on another page)"])


def test_non_tables_are_not_worth_cropping():
    t = table(AE)
    assert not worth_cropping(t, ["a 900-character cell: a frame around text, not a table"])
    assert not worth_cropping(t, ["single column", "merged columns (several values stacked in one cell)"])
    assert not worth_cropping(t, ["mostly empty (30% filled)"])
    assert not worth_cropping(table([["468 470 469"]]), ["fewer than 2 rows", "merged columns"])


def test_uncaptioned_next_page_piece_continues_a_rejected_table():
    # MOUNJARO Table 5 (p24, merged columns) and its rest at the top of p25, whose
    # columns were split differently: still the same table.
    t5 = table([["", "468 470 469 469"], ["Baseline (mean)", "8.3 8.3 8.3 8.3"]],
               page=24, caption="Table 5: Results at Week 40", below=0)
    rest = table([["Body weight", "-5.7", "-7.6"], ["Change", "-1.9", "-2.0"]], page=25, above=1)
    assert rejected_continues(t5, rest)


def test_rejected_table_is_not_continued_by_a_captioned_distant_or_other_section_piece():
    t5 = table([["", "468 470"], ["Baseline", "8.3 8.3"]], page=24, caption="Table 5: Results", below=0)
    assert not rejected_continues(t5, table(AE, page=25, caption="Table 6: Results"))   # own caption
    assert not rejected_continues(t5, table(AE, page=26))                              # not the next page
    assert not rejected_continues(t5, table(AE, page=25, above=8))                     # text in between
    other = Section("Full Prescribing Information > 14 CLINICAL STUDIES", "Full Prescribing Information", "14", "14")
    assert not rejected_continues(t5, table(AE, page=25, section=other))


def test_a_frame_around_a_page_of_text_is_rejected():
    # BYETTA p7: the page border was detected as a table; one cell holds the whole page.
    rows = [["Hypoglycemia\n" + "Table 1 summarizes the incidence of hypoglycemia. " * 20, None, None],
            ["", "Placebo", "BYETTA 5 mcg"], ["N", "77", "77"]]
    assert any("frame" in p for p in problems(table(rows)))


def test_a_piece_of_only_label_rows_still_has_search_text():
    rows = [["", "A", "B"]] + [[f"Group {i}", "", ""] for i in range(40)]
    assert all(search for _, search in render(table(rows), 300))


def test_one_row_one_column_and_empty_tables_are_rejected():
    assert problems(table([["Adverse Reaction", "Placebo"]]))
    assert problems(table([["a"], ["b"], ["c"]]))
    assert problems(table([["x", "", "", ""], ["", "", "", "y"], ["", "", "", ""]]))


# ------------------------------------------------------------ rendering

def test_header_rows_stop_at_the_first_data_row():
    assert header_rows(AE) == 3
    assert header_rows([["Dose", "A", "B"], ["", "10", "20"], ["x", "1", "2"]]) == 1   # numbers = data


def test_column_labels_fill_spanning_cells_and_stack_header_rows():
    assert column_labels(AE[:3]) == ["", "Number of Patients (%) JANUVIA 100 mg N = 443",
                                     "Number of Patients (%) Placebo N = 363"]


def test_row_sentences_pair_each_value_with_its_column():
    labels = ["", "JANUVIA", "Placebo"]
    assert row_sentences(labels, [["Headache", "9 (5.1)", "7 (3.9)"]]) == \
        ["Headache: JANUVIA 9 (5.1); Placebo 7 (3.9)"]


def test_group_rows_prefix_the_rows_under_them():
    labels = ["", "JARDIANCE 10 mg", "Placebo"]
    body = [["HbA1c (%)", "HbA1c (%)", "HbA1c (%)"], ["Baseline (mean)", "7.9", "7.9"],
            ["Body Weight", "", ""], ["Baseline (mean) in kg", "78", "78"]]
    assert row_sentences(labels, body) == [
        "", "HbA1c (%) - Baseline (mean): JARDIANCE 10 mg 7.9; Placebo 7.9",
        "", "Body Weight - Baseline (mean) in kg: JARDIANCE 10 mg 78; Placebo 78"]


def test_label_rows_inside_a_numeric_table_name_the_columns_below_them():
    # JANUVIA Table 1: each study block starts with its own arm names and group sizes.
    labels = ["", "Number of Patients (%)", "Number of Patients (%)"]
    body = [["Monotherapy", "JANUVIA 100 mg", "Placebo"],
            ["", "N = 443", "N = 363"],
            ["Nasopharyngitis", "23 (5.2)", "12 (3.3)"],
            ["With Pioglitazone", "JANUVIA + Pioglitazone", "Placebo + Pioglitazone"],
            ["Headache", "9 (5.1)", "7 (3.9)"]]
    assert row_sentences(labels, body) == [
        "", "",
        "Monotherapy - Nasopharyngitis: JANUVIA 100 mg N = 443 23 (5.2); Placebo N = 363 12 (3.3)",
        "",
        "With Pioglitazone - Headache: JANUVIA + Pioglitazone 9 (5.1); Placebo + Pioglitazone 7 (3.9)"]


def test_shared_leading_words_of_column_labels_are_dropped():
    assert strip_shared_prefix(["Number of Patients (%) JANUVIA", "Number of Patients (%) Placebo"]) == \
        ["JANUVIA", "Placebo"]
    assert strip_shared_prefix(["JANUVIA 100 mg", "JANUVIA 50 mg"]) == ["100 mg", "50 mg"]
    # Kept whole when nothing is shared, when a label would become empty, or for one column.
    assert strip_shared_prefix(["JANUVIA", "Placebo"]) == ["JANUVIA", "Placebo"]
    assert strip_shared_prefix(["Placebo", "Placebo N = 363"]) == ["Placebo", "Placebo N = 363"]
    assert strip_shared_prefix(["Number of Patients"]) == ["Number of Patients"]
    assert strip_shared_prefix(["", "N = 1", "N = 2"]) == ["", "1", "2"]


def test_long_captions_are_shortened_for_embedding_only():
    cap = "Table 1: " + "Placebo-Controlled Clinical Studies of JANUVIA " * 6
    assert len(short_caption(cap)) <= 120
    assert cap.startswith(short_caption(cap))
    assert short_caption("Table 2: Hypoglycemia") == "Table 2: Hypoglycemia"
    [(text, search)] = render(table(AE, caption=cap), 2000)
    assert text.startswith(cap)                          # stored whole
    assert search.splitlines()[0] == short_caption(cap)  # embedded short


def test_text_tables_have_no_label_rows():
    # JARDIANCE dosage table: rows of words are data, not labels.
    labels = ["Population", "Indication", "Recommended Dosage"]
    body = [["Adults", "Heart failure", "10 mg orally once daily"],
            ["", "Reduce the risk of cardiovascular death in patients with type 2 diabetes", ""],
            ["", "Glycemic control", "10 mg, may increase to 25 mg"]]
    assert row_sentences(labels, body) == [
        "Adults: Indication Heart failure; Recommended Dosage 10 mg orally once daily",
        "Indication Reduce the risk of cardiovascular death in patients with type 2 diabetes",
        "Indication Glycemic control; Recommended Dosage 10 mg, may increase to 25 mg"]


def test_render_gives_caption_markdown_and_row_sentences():
    [(text, search)] = render(table(AE, caption="Table 1: AEs"), 2000)
    lines = text.splitlines()
    assert lines[0] == "Table 1: AEs"
    assert lines[1].startswith("| ") and "Placebo" in lines[1]
    assert lines[2].startswith("|---|")
    assert "| Nasopharyngitis | 23 (5.2) | 12 (3.3) |" in lines
    assert "Nasopharyngitis: JANUVIA 100 mg N = 443 23 (5.2); Placebo N = 363 12 (3.3)" in search
    assert "Number of Patients (%) JANUVIA 100 mg N = 443" in text    # markdown keeps the full header
    assert search.startswith("Table 1: AEs")


def test_large_tables_are_split_by_rows_with_the_header_repeated():
    rows = AE[:3] + [[f"Reaction {i}", f"{i} (1.0)", f"{i} (2.0)"] for i in range(60)]
    pieces = render(table(rows, caption="Table 1: AEs"), 600)
    assert len(pieces) > 1
    for k, (text, search) in enumerate(pieces):
        assert len(text) <= 600
        assert text.splitlines()[0] == ("Table 1: AEs" + (" (continued)" if k else ""))
        assert "Placebo" in text.splitlines()[1]          # header in every piece
    body_rows = [l for text, _ in pieces for l in text.splitlines() if l.startswith("| Reaction")]
    assert len(body_rows) == 60                            # every row exactly once


def test_pipes_in_cells_do_not_break_the_markdown():
    [(text, _)] = render(table([["a", "b"], ["x|y", "1"]]), 2000)
    assert "| x/y | 1 |" in text
