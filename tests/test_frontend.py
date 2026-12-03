"""Static checks for frontend/ (index.html, app.js, style.css and the vendored Chart.js).

These tests read files only: no browser, no server, no network. They check the rules in RULES.md
that can be checked from the source. How the page behaves (charts, the sort progress, the error
message when the backend is off) was checked by hand in a real browser, because there is no
JavaScript test runner on this project.
"""

import hashlib
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent / "frontend"
HTML = (ROOT / "index.html").read_text(encoding="utf-8")
JS = (ROOT / "app.js").read_text(encoding="utf-8")
CSS = (ROOT / "style.css").read_text(encoding="utf-8")
VENDOR = ROOT / "vendor"
CHART = VENDOR / "chart.umd.min.js"
CHART_SHA256 = "3f288f4f26882c26b58931fb586a9b4f30370b5de38d69dc005b0bd05b08e113"

SECTIONS = ["hero", "groups", "complaints", "trends", "report", "scores", "coverage"]
CONTROLS = ["model-select", "period-select", "topn-select", "sorter-select", "amount-select", "sort-button",
            "refresh-button", "report-button", "backend-status", "model-status", "model-note", "synthetic-banner",
            "set-select", "set-delete", "set-state", "add-panel", "drop-zone", "file-input", "paste-box", "add-button",
            "add-state", "download-button", "topics-note", "scope-select", "results-scope"]
ROUTES = {"/sort", "/sort/status", "/results", "/report", "/score", "/status", "/datasets", "/datasets/", "/upload", "/paste"}


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.tags: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        self.tags.append((tag, values))
        if "id" in values and values["id"]:
            self.ids.append(values["id"])


PAGE = Page()
PAGE.feed(HTML)


# --- The files ------------------------------------------------------------------------------


def test_the_three_files_and_the_vendored_chart_library_exist() -> None:
    for name in ("index.html", "app.js", "style.css", "vendor/chart.umd.min.js", "vendor/LICENSE-chartjs.md",
                 "vendor/VERSION.md"):
        assert (ROOT / name).is_file(), name


def test_the_chart_library_is_the_pinned_copy() -> None:
    data = CHART.read_bytes()
    assert hashlib.sha256(data).hexdigest() == CHART_SHA256
    assert b"Chart.js v4.6.2" in data[:200]
    assert "MIT" in (VENDOR / "LICENSE-chartjs.md").read_text()
    assert CHART_SHA256 in (VENDOR / "VERSION.md").read_text()


# --- The page has everything it should ---------------------------------------------------------


def test_every_section_and_control_is_in_the_page() -> None:
    for name in [*SECTIONS, *CONTROLS]:
        assert name in PAGE.ids, name
    assert len(PAGE.ids) == len(set(PAGE.ids)), "duplicate ids"


def test_every_section_has_a_heading_a_state_slot_and_most_have_a_body() -> None:
    for name in SECTIONS:
        block = re.search(rf'<section id="{name}".*?</section>', HTML, re.S)
        assert block, name
        assert "<h2" in block.group(0) and "data-state" in block.group(0)


def test_charts_have_labels_and_a_table_next_to_them() -> None:
    canvases = [attrs for tag, attrs in PAGE.tags if tag == "canvas"]
    assert len(canvases) >= 4
    for attrs in canvases:
        assert attrs.get("role") == "img" and attrs.get("aria-label")
    assert HTML.count("<table") >= 4


def test_the_synthetic_banner_slot_is_the_first_thing_in_the_page() -> None:
    body = HTML[HTML.index("<body>") + len("<body>"):].lstrip()
    assert body.startswith('<div id="synthetic-banner"')
    assert "hidden" in re.search(r'<div id="synthetic-banner"[^>]*>', HTML).group(0)


def test_the_page_is_readable_on_a_phone_and_in_one_language() -> None:
    assert '<html lang="en">' in HTML
    assert 'name="viewport"' in HTML and "width=device-width" in HTML
    assert "@media (max-width" in CSS


def test_motion_is_switched_off_for_people_who_prefer_less() -> None:
    assert "prefers-reduced-motion" in CSS and "prefers-reduced-motion" in JS


# --- Offline, safe, no secrets -------------------------------------------------------------------


def test_the_page_loads_only_local_scripts_and_styles() -> None:
    sources = [attrs["src"] for tag, attrs in PAGE.tags if tag == "script" and attrs.get("src")]
    sheets = [attrs["href"] for tag, attrs in PAGE.tags if tag == "link"]
    assert sources == ["vendor/chart.umd.min.js", "app.js"]
    assert sheets == ["style.css"]
    for tag, attrs in PAGE.tags:
        if tag == "script":
            assert "src" in attrs, "no inline scripts"
        for key in ("src", "href"):
            value = attrs.get(key)
            if value and tag != "a":
                assert not re.match(r"(?i)(https?:)?//", value), value


def test_no_inline_scripts_styles_or_event_handlers_in_the_html() -> None:
    assert "<style" not in HTML
    for tag, attrs in PAGE.tags:
        assert "style" not in attrs, tag
        assert not any(name.startswith("on") for name in attrs), tag


def test_a_content_security_policy_allows_only_the_page_and_the_local_api() -> None:
    # 'self' is the backend that serves the page; the two :8000 addresses are for the older page on :8080.
    policy = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', HTML).group(1)
    assert "default-src 'none'" in policy and "script-src 'self'" in policy
    assert "unsafe-inline" not in policy and "unsafe-eval" not in policy
    connect = re.search(r"connect-src ([^;]+)", policy).group(1).split()
    assert sorted(connect) == ["'self'", "http://127.0.0.1:8000", "http://localhost:8000"]


def test_the_css_loads_nothing_from_outside() -> None:
    assert "@import" not in CSS and "url(" not in CSS
    assert not re.search(r"https?://", CSS)


def test_the_script_talks_only_to_the_local_backend() -> None:
    code = re.sub(r"/\*.*?\*/", "", JS, flags=re.S)
    assert "https://" not in code
    assert code.count("http://") == 1
    assert 'const API_BASE = location.port === "8080" ? "http://" + API_HOST + ":8000" : "";' in code
    assert 'API_HOST = location.hostname === "localhost" ? "localhost" : "127.0.0.1"' in JS
    assert '":8000"' in JS


def test_only_the_known_backend_routes_are_called() -> None:
    called = set(re.findall(r'api\(\s*"(/[a-z/]+)', JS))
    assert called == ROUTES


def test_api_text_never_goes_in_as_html_and_nothing_is_evaluated() -> None:
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function",
                   "setTimeout(\"", "setInterval(\"", "srcdoc", "javascript:"):
        assert banned not in JS, banned
    assert "setAttribute(\"style\"" not in JS  # blocked by the CSP; use element.style instead


def test_no_keys_tokens_or_secrets() -> None:
    for text in (HTML, JS, CSS):
        assert not re.search(r"(?i)(api[_-]?key|secret|token|password|bearer|authorization)", text)
        assert not re.search(r"sk-[A-Za-z0-9]{10,}", text)


def test_the_page_never_calls_an_ai_or_stores_comment_text() -> None:
    lowered = JS.lower()
    for banned in ("ollama", "openai", "anthropic", "generate(", "localstorage", "sessionstorage", "indexeddb"):
        assert banned not in lowered, banned


def test_the_script_does_not_count_rank_score_or_sort_results() -> None:
    # Sorting, ranking and counting belong to the backend (RULES.md). The page shows rows in the order it gets them.
    for banned in (".sort(", ".toSorted(", ".reduce(", "groupBy"):
        assert banned not in JS, banned


def test_no_group_or_comment_text_is_typed_in_the_script() -> None:
    # Group names come from the backend; colours go by position in its fixed order.
    for name in ("praise", "complaint", "spam", "suggestion", "content request"):
        assert f'"{name}"' not in JS and f"'{name}'" not in JS, name


# --- Wording ---------------------------------------------------------------------------------------


def test_the_page_says_what_to_do_when_the_backend_is_off() -> None:
    assert "The backend is not running." in JS
    assert ".venv/bin/python -m backend.main" in JS
    assert "Backend not running" in JS


def test_the_page_never_shows_a_perfect_score_it_did_not_get() -> None:
    assert '"100.0"' in JS and "Math.floor" in JS  # the same rule score.py uses


@pytest.mark.parametrize("word", ["successfully", "simply", "leverage", "seamless"])
def test_no_filler_words_in_the_page(word: str) -> None:
    assert word not in HTML.lower() and word not in JS.lower()


# --- Choosing how many comments to sort ---------------------------------------------------------------


def test_how_many_asks_the_backend_to_pick_and_never_picks_in_the_page() -> None:
    assert 'pick: "random"' in JS and 'pick: "labelled"' in JS
    for banned in ("Math.random", "shuffle"):
        assert banned not in JS, banned


def test_the_numbers_refresh_while_sorting_without_replacing_them_with_errors() -> None:
    assert "LIVE_REFRESH_EVERY" in JS and "fetchResults(true)" in JS
    assert "if (quiet) return;" in JS
    # The retry button gets a click event as its argument, so it must not be able to switch quiet mode on.
    assert "function loadResults() {\n    return fetchResults(false);" in JS


def test_the_page_says_when_the_sorter_is_not_ready() -> None:
    assert "Sorter not ready" in JS and "Showing saved results still works." in JS


# --- logreg is the default sorter (open decision 4, 2026-11-29) -------------------------------------------------


def _js_list(name: str) -> str:
    match = re.search(rf"const {name} = (\[[^\]]*\]);", JS)
    assert match, name
    return match.group(1)


def test_logreg_is_first_in_both_model_menus_so_it_is_the_default() -> None:
    assert _js_list("SORT_MODELS") == '["logreg", ...GEMMA_MODELS]'
    assert _js_list("RESULT_MODELS") == '[...SORT_MODELS, "xgboost"]'
    assert _js_list("GEMMA_MODELS") == '["gemma4:e4b", "gemma4:e2b"]'
    assert 'fillSelect($("#sorter-select"), SORT_MODELS, SORT_MODELS[0])' in JS
    assert 'fillSelect($("#model-select"), RESULT_MODELS, RESULT_MODELS[0])' in JS


def test_the_brief_is_only_ever_written_by_a_gemma_model() -> None:
    assert 'writer_model: $("#sorter-select").value' not in JS
    assert 'if (GEMMA_MODELS.includes($("#sorter-select").value)) query.set("writer_model"' in JS


def test_the_page_explains_the_chosen_sorter_and_that_logregs_score_is_not_real_world() -> None:
    assert 'id="sorter-note"' in HTML
    assert "No AI model runs" in JS and "not real-world accuracy yet" in JS
    assert '$("#sorter-select").addEventListener("change", showSorterNote)' in JS
    assert "Sorting uses logreg" in HTML


def test_the_status_pill_names_the_sorter_and_warns_when_the_brief_cannot_be_written() -> None:
    assert '"Sorter ready: " + sorter' in JS
    assert "status.default_sort_model" in JS and "status.brief_ready" in JS


# --- Adding your own comments, switching sets, downloading the brief --------------------------------------------


def test_real_or_made_up_must_be_chosen_before_anything_can_be_added() -> None:
    assert HTML.count('name="realness"') == 2 and "checked" not in re.search(r"<fieldset.*?</fieldset>", HTML, re.S).group(0)
    assert re.search(r'<button id="add-button"[^>]*disabled', HTML)
    assert "!chosen" in JS and "synthetic" in JS


def test_the_file_is_sent_as_it_is_and_the_page_never_reads_comment_text_itself() -> None:
    assert "body: pickedFile" in JS and "application/octet-stream" in JS
    for banned in ("FileReader", ".text()", ".arrayBuffer()", "Papa", "XLSX", "split(\",\")"):
        assert banned not in JS, banned


def test_deleting_a_set_asks_first_and_says_it_cannot_be_undone() -> None:
    assert "window.confirm(" in JS and "This cannot be undone." in JS
    assert re.search(r'id="set-delete"[^>]*hidden', HTML), "the demo cannot be deleted, so the button starts hidden"


def test_the_help_box_says_there_is_no_official_export_button_and_warns_about_names() -> None:
    assert "How do I get my comments into a file?" in HTML
    assert "no official button" in HTML and "cannot catch a name typed inside a comment" in HTML
    assert "stay on this computer" in HTML


def test_the_brief_is_downloaded_with_its_synthetic_banner_and_check_note() -> None:
    assert "fanvoice-brief.md" in JS and "lastReport.banner" in JS and "lastReport.check_note" in JS
    assert 'id="download-button"' in HTML and re.search(r'id="download-button"[^>]*hidden', HTML)
    assert "revokeObjectURL" in JS


def test_the_page_shows_where_the_topics_came_from() -> None:
    assert "topics_note" in JS and 'id="topics-note"' in HTML


def test_a_chart_is_stopped_before_it_is_destroyed_and_not_animated_again() -> None:
    body = JS[JS.index("function drawChart"):JS.index("// ---------- rendering the results")]
    assert body.index(".stop()") < body.index(".destroy()") and "animation: false" in body


def test_the_page_says_why_the_add_button_is_off() -> None:
    assert 'id="add-hint"' in HTML and "Choose real or made-up" in HTML
    assert "Drop a file or paste some comments." in JS and "Choose whether these comments are real or made-up." in JS


# --- The restructured page: the answer first, developer controls under "Advanced" -----------------------------------


def test_the_answer_is_the_first_tab_and_the_only_panel_shown_to_start_with() -> None:
    tabs = re.findall(r'<button type="button" class="tab" role="tab" id="tab-([a-z]+)"', HTML)
    assert tabs == ["overview", "groups", "complaints", "trends", "brief", "evaluation"]
    assert not re.search(r'<div id="panel-overview"[^>]*hidden', HTML)
    for name in tabs[1:]:
        assert re.search(rf'<div id="panel-{name}"[^>]*hidden', HTML), name
    overview = re.search(r'<div id="panel-overview".*?(?=<div id="panel-groups")', HTML, re.S).group(0)
    assert 'id="hero"' in overview and 'id="summary"' in overview


def test_the_developer_controls_are_under_advanced_and_the_simple_ones_are_not() -> None:
    advanced = re.search(r'<details id="advanced".*?</details>', HTML, re.S).group(0)
    for name in ("sorter-select", "model-select", "period-select", "topn-select", "refresh-button"):
        assert f'id="{name}"' in advanced, name
    for name in ("amount-select", "sort-button", "sort-progress"):
        assert f'id="{name}"' not in advanced, name
    assert "Sort my comments" in HTML


def test_the_page_has_a_three_step_guide_that_is_hidden_once_something_is_sorted() -> None:
    steps = re.search(r'<ol id="steps".*?</ol>', HTML, re.S).group(0)
    assert steps.count("<li") == 3 and 'data-step="3"' in steps
    assert "showSteps(true)" in JS and "showSteps(false, problem.code)" in JS
    assert "list.hidden = sorted" in JS and "aria-current" in JS


def test_before_anything_is_sorted_one_message_is_shown_instead_of_four_empty_sections() -> None:
    assert "Nothing sorted yet. Press “Sort my comments”" in JS
    assert "!sorted" in JS and "DETAIL_SECTIONS" in JS


def test_wide_screens_get_a_setup_column_beside_the_results_and_phones_one_column() -> None:
    assert "@media (min-width: 1000px)" in CSS and "grid-template-columns: 320px minmax(0, 1fr)" in CSS
    assert "position: sticky" in CSS and ".side { order: 2;" in CSS
    assert 'class="layout"' in HTML and 'class="side"' in HTML and 'class="content"' in HTML
    assert HTML.index('class="side"') < HTML.index('class="content"'), "the setup column is the left one"


def test_a_sort_switches_the_results_to_the_model_that_is_sorting() -> None:
    # "Show results from" is under Advanced; without this a creator who picks the small model sees an empty page.
    assert "function showResultsFrom(model)" in JS and "showResultsFrom(model);" in JS


def test_saved_results_from_another_model_are_found_instead_of_showing_nothing_sorted() -> None:
    assert "async function modelWithResults()" in JS and "fetchResults(false, true)" in JS
    # The retry button gets a click event as its argument; loadResults must still pass only `false`.
    assert "function loadResults() {\n    return fetchResults(false);" in JS


# --- The design pass: light and dark themes, bars, hover zoom ---------------------------------------------------------


def test_there_is_a_dark_and_a_light_theme_that_follow_the_computers_setting() -> None:
    assert "@media (prefers-color-scheme: light)" in CSS and "color-scheme: dark" in CSS and "color-scheme: light" in CSS
    light = CSS[CSS.index("@media (prefers-color-scheme: light)"):]
    for name in ("--bg", "--surface", "--text", "--muted", "--accent", "--danger", "--g1", "--g7", "--t1", "--t8"):
        assert f"{name}:" in CSS.split("@media (prefers-color-scheme: light)")[0], f"dark {name}"
        assert f"{name}:" in light, f"light {name}"


def test_the_charts_take_their_colours_from_the_stylesheet_and_redraw_when_the_theme_changes() -> None:
    assert 'read("--g" + n' in JS and "function loadTheme()" in JS
    assert "prefers-color-scheme: dark" in JS and "loadTheme();\n      refreshAll();" in JS
    for typed_in in ("#a8d5ba", "#262b2f", "#5d6b64", "#14201a", "rgba(168, 213, 186"):
        assert typed_in not in JS, typed_in  # the dark theme's colours live in style.css only


def test_the_groups_chart_is_a_bar_chart_with_the_mixed_part_paler() -> None:
    body = JS[JS.index("function renderGroups"):JS.index("function renderComplaints")]
    assert 'type: "bar"' in body and "doughnut" not in body and "groups-caption" in body
    assert "centerText" not in JS


def test_things_grow_a_little_under_the_cursor_but_not_for_people_who_want_less_motion() -> None:
    block = CSS[CSS.index("/* Hover:"):CSS.index("/* Gentle entrance")]
    assert block.lstrip("/* ").startswith("Hover") and "@media (prefers-reduced-motion: no-preference)" in block
    for selector in (".runner:hover", ".hero-card:hover", "button:hover:not(:disabled)", ".steps li:hover"):
        assert selector in block, selector
    assert "scale(1.0" in block


def test_the_entrance_animation_does_not_hold_a_transform_that_would_block_the_hover_zoom() -> None:
    assert ".block, .hero-card, .runner { animation: rise 0.5s ease backwards; }" in CSS
    assert "ease both" not in CSS


def test_a_chart_of_the_same_kind_is_updated_in_place_instead_of_destroyed() -> None:
    body = JS[JS.index("function drawChart"):JS.index("// ---------- rendering the results")]
    assert 'existing.update("none")' in body and body.index('existing.update("none")') < body.index(".destroy()")


# --- Clearer counts, a summary, jump links, ranking note, evaluation terms ---------------------------------------------


def test_every_section_sits_in_exactly_one_tab_panel_and_the_old_jump_links_are_gone() -> None:
    assert 'id="section-nav"' not in HTML and "section-nav" not in JS
    placement = {
        "overview": ["hero", "summary"], "groups": ["groups", "complaints", "coverage"],
        "trends": ["trends"], "brief": ["report"], "evaluation": ["scores"],
    }
    starts = {name: HTML.index(f'<div id="panel-{name}"') for name in placement}
    ordered = sorted(starts, key=starts.get)
    for index, name in enumerate(ordered):
        end = starts[ordered[index + 1]] if index + 1 < len(ordered) else HTML.index("</main>")
        panel = HTML[starts[name]:end]
        for section_id in placement[name]:
            assert f'<section id="{section_id}"' in panel, (name, section_id)
    for section_id in SECTIONS:
        assert HTML.count(f'<section id="{section_id}"') == 1, section_id


def test_the_page_says_which_comments_the_numbers_are_about_using_the_backends_own_counts() -> None:
    assert 'id="results-scope"' in HTML and "function renderScope(data)" in JS
    for item in ("counted", "comments_in_table", "not_sorted"):
        assert f'"{item}"' in JS, item
    assert "not sorted by this model yet" in JS


def test_the_sort_amount_is_explained_and_points_to_show_results_for() -> None:
    assert "Sort how many?" in HTML and "sets how many comments the next sort does" in HTML
    assert "the results then show that sample" in HTML and "Show results for" in HTML


def test_there_is_a_summary_built_from_counted_data_only() -> None:
    assert 'id="summary"' in HTML and "function renderSummary(data)" in JS
    body = JS[JS.index("function renderSummary"):JS.index("function renderGroups")]
    for field in ("data.top_requests", "data.most_complained", "coverageCount("):
        assert field in body, field


def test_the_ranking_note_matches_how_the_backend_ranks() -> None:
    # counts.py ranks by comments, then likes, then name: likes only break a tie.
    assert "ranked by how many fans asked for the topic" in HTML and "only break a tie" in HTML


def test_the_trend_charts_show_fewer_date_labels() -> None:
    assert "maxTicksLimit: 6" in JS and "autoSkip: true" in JS
    assert "function shortDate(label)" in JS and "this.getLabelForValue(value)" in JS


def test_the_groups_chart_has_a_key_that_explains_the_paler_mixed_language_part() -> None:
    key = re.search(r'<p class="key">.*?</p>', HTML, re.S).group(0)
    assert "mixed-language" in key.lower() and "paler" in key


def test_the_evaluation_section_is_easy_to_find_and_explains_its_terms() -> None:
    assert "How the sorting was evaluated" in HTML and ">Evaluation</button>" in HTML
    glossary = re.search(r'<details class="glossary">.*?</details>', HTML, re.S).group(0)
    for term in ("Macro-F1", "Cohen’s kappa", "Out-of-fold predictions", "Accuracy", "Baseline"):
        assert term in glossary, term


def test_the_made_up_data_reminder_sits_by_the_evaluation_and_follows_the_data_label() -> None:
    assert re.search(r'id="scores-reminder"[^>]*hidden', HTML)
    assert "not real-world accuracy" in HTML
    assert 'getElementById("scores-reminder").hidden = false' in JS and 'getElementById("scores-reminder").hidden = true' in JS


def test_the_comments_panel_can_be_folded_and_names_the_open_set() -> None:
    assert re.search(r'<details id="comments-panel" class="fold" open>', HTML) and 'id="start-brief"' in HTML
    assert "start-brief" in JS


# --- Refinement: serif only where it belongs, calmer cards, clearer labels, FanVoice wording -------------------------------


def test_the_serif_typeface_is_only_for_the_wordmark_and_the_top_result() -> None:
    uses = [line.strip() for line in CSS.splitlines() if "var(--serif)" in line and not line.strip().startswith("--serif")]
    assert len(uses) == 2, uses
    assert any(line.startswith("h1 {") for line in uses) and any(".hero-card .topic" in line for line in uses)
    assert not re.search(r"h2[^{]*\{[^}]*--serif", CSS)


def test_only_the_top_result_keeps_a_strong_card_while_charts_and_tables_sit_on_the_page() -> None:
    chart = re.search(r"^\.chart-card \{[^}]*\}", CSS, re.M).group(0)
    table = re.search(r"^\.table-wrap \{[^}]*\}", CSS, re.M).group(0)
    hero = re.search(r"^\.hero-card \{[^}]*\}", CSS, re.M | re.S).group(0)
    for plain in (chart, table):
        assert "background" not in plain and "box-shadow" not in plain
    assert "box-shadow" in hero and "border: 1px solid var(--gold)" in hero


def test_the_top_request_says_what_its_numbers_count() -> None:
    assert "content-request comments about this topic" in JS and "likes on those comments" in JS
    assert "of those comments are mixed-language" in JS
    for old in ("fans asked for it", "likes on those requests"):
        assert old not in JS, old


def test_headings_and_controls_use_wording_that_belongs_to_fanvoice() -> None:
    for old in ("What your audience says", "Complaint radar", "Over time</h2>", "At a glance", "What was counted", ">Period<", ">Top requests<"):
        assert old not in HTML, old
    for new in ("What fans are writing", "Where fans complain", "How it shifts over time", "Key numbers", "Comments to analyse",
                "What the counts cover", "Group trends by", "Topics to show", "Sorting model", "Results from model"):
        assert new in HTML, new


def test_the_tables_next_to_the_trend_charts_use_the_charts_colours() -> None:
    assert "if (column.dot) th.append(dot(column.dot))" in JS
    assert 'plainTable("trend-table", trend, (key) => (key === "total" ? null : groupColor(key)))' in JS
    assert "TOPIC_COLORS[index % TOPIC_COLORS.length]);" in JS and 'plainTable("topic-table", topics, (key, index)' in JS


def test_the_honest_presentation_is_kept() -> None:
    assert 'id="synthetic-banner"' in HTML and "Nothing here is sent to an outside service." in HTML
    assert "not real-world accuracy" in HTML and "How the sorting was evaluated" in HTML


# --- Show results for: the same comments the sorter picks ---------------------------------------------------------------


def test_the_page_has_a_show_results_for_menu_next_to_the_scope_line() -> None:
    assert re.search(r'<label>Show results for\s*<select id="scope-select"></select>', HTML)
    assert HTML.index('id="scope-select"') < HTML.index('id="results-scope"') < HTML.index('id="ranking-note"')


def test_the_menu_offers_the_same_choices_as_sort_how_many_and_the_labelled_ones_only_with_labels() -> None:
    for value in ('"all"', '"random-300"', '"random-1000"', '"labelled"'):
        assert f"value: {value}" in JS, value
    assert "[...SCOPES, LABELLED_SCOPE] : SCOPES" in JS and "function setScopeOptions(labelsSet)" in JS
    assert "setScopeOptions(labelsSet);" in JS


def test_the_scope_is_sent_with_the_results_and_the_brief() -> None:
    assert 'scope: $("#scope-select").value' in JS
    assert JS.count('scope: $("#scope-select").value') == 2, "one for /results and one for /report"


def test_sorting_a_sample_shows_that_sample_and_changing_the_menu_reloads_and_clears_the_brief() -> None:
    assert "function showResultsFor(scope)" in JS and "showResultsFor(amount.value);" in JS
    assert '"scope-select"]' in JS and 'if (id === "scope-select") resetReport();' in JS
    assert '$("#scope-select").value = "all";' in JS, "a different comment set starts on all comments"


def test_the_scope_line_names_the_sample_being_shown() -> None:
    assert "SCOPE_NAMES[data.scope]" in JS and "the 300-comment sample" in JS and "the hand-labelled comments" in JS
    assert "SCOPE_NAMES[lastReport.scope]" in JS, "the downloaded brief says which comments it covers"


def test_starting_a_sort_shows_the_chosen_comments_straight_away() -> None:
    assert "showResultsFor(amount.value);\n      fetchResults(true);" in JS


# --- Tabs: a setup column and five panels ---------------------------------------------------------------------------


def test_the_tab_bar_follows_the_tabs_pattern_and_is_hidden_until_something_is_sorted() -> None:
    bar = re.search(r'<div id="tabs"[^>]*>', HTML).group(0)
    assert 'role="tablist"' in bar and "hidden" in bar
    assert HTML.count('role="tab"') == 6 and HTML.count('role="tabpanel"') == 6
    assert HTML.count('aria-selected="true"') == 1
    for name in ("overview", "groups", "complaints", "trends", "brief", "evaluation"):
        assert f'aria-controls="panel-{name}"' in HTML and f'aria-labelledby="tab-{name}"' in HTML
    assert 'getElementById("tabs").hidden = !sorted' in JS and 'selectTab("overview");' in JS


def test_tabs_switch_by_click_and_arrow_keys_and_charts_measure_themselves_again() -> None:
    assert "function selectTab(name, focus)" in JS and "function wireTabs()" in JS and "wireTabs();" in JS
    for key in ("ArrowRight", "ArrowLeft", "Home", "End"):
        assert key in JS, key
    assert "button.tabIndex = on ? 0 : -1;" in JS and "charts[id].resize()" in JS


def test_the_ranking_rule_is_one_click_away_and_the_sort_note_is_short() -> None:
    assert re.search(r'<details class="how-ranked">\s*<summary>How is this ranked\?</summary>', HTML)
    note = re.search(r'<p class="note">This sets how many comments the next sort does.*?</p>', HTML, re.S).group(0)
    assert len(note) < 260
    assert "A few minutes for 300 comments" not in HTML


def test_tab_buttons_do_not_grow_on_hover_like_the_other_buttons() -> None:
    assert "button.tab:hover:not(:disabled) { transform: none; }" in CSS


# --- Top 3 complaints: the fans' own words ---------------------------------------------------------------------


def test_there_is_a_top_complaints_card_next_to_where_fans_complain() -> None:
    assert 'id="top-complaints"' in HTML and 'id="top-complaints-list"' in HTML
    assert HTML.index('id="complaints"') < HTML.index('id="top-complaints"')
    assert "Top 3 complaints" in HTML and "no usernames" in HTML
    assert '"top-complaints"' in JS.split("const RESULT_SECTIONS")[1].split(";")[0]
    assert "renderTopComplaints(data);" in JS


def test_complaint_text_is_only_ever_set_as_plain_text() -> None:
    body = JS.split("function renderTopComplaints")[1].split("\n  }\n")[0]
    assert 'el("blockquote", { text: row.text })' in body
    assert "innerHTML" not in body and "insertAdjacentHTML" not in body
    assert "No complaints in these comments." in body


def test_complaints_have_their_own_tab_right_after_what_fans_write() -> None:
    assert '>Major complaints</button>' in HTML
    assert HTML.index('id="tab-groups"') < HTML.index('id="tab-complaints"') < HTML.index('id="tab-trends"')
    panel = re.search(r'<div id="panel-complaints".*?(?=<div id="panel-trends")', HTML, re.S).group(0)
    assert 'id="complaints"' in panel and 'id="top-complaints"' in panel
    groups = re.search(r'<div id="panel-groups".*?(?=<div id="panel-complaints")', HTML, re.S).group(0)
    assert 'id="complaints"' not in groups and 'id="coverage"' in groups


def test_one_video_or_none_gets_a_line_instead_of_a_one_bar_chart() -> None:
    body = JS.split("function renderComplaints")[1].split("\n  function ")[0]
    assert "rows.length < 2" in body and "detail.hidden = true" in body and "detail.hidden = false" in body
    assert "of this video's comments are complaints" in body and "of these comments are complaints" in body
    assert "data.complaint_group" in body          # the group name comes from the backend
    assert 'id="complaints-line"' in HTML and 'id="complaints-detail"' in HTML
    assert "two or more videos" in HTML


def test_switching_tabs_slides_the_new_panel_in_from_the_direction_of_travel() -> None:
    body = JS.split("function selectTab")[1].split("\n  }\n")[0]
    assert 'panel.dataset.enter = to > from ? "next" : "back"' in body
    assert "to !== from" in body                      # clicking the open tab again does not animate
    motion = CSS.split("@media (prefers-reduced-motion: no-preference)")[-1]
    assert '.tabpanel[data-enter="next"] { animation: panel-next' in motion
    assert '.tabpanel[data-enter="back"] { animation: panel-back' in motion
    assert "@keyframes panel-next" in CSS and "@keyframes panel-back" in CSS
    # people who ask their computer for reduced motion get no animation at all
    assert "*, *::before, *::after { animation: none !important; transition: none !important; }" in CSS
