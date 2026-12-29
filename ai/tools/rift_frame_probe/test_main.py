import argparse
import io
import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from main import (
    EXIT_CLEAN,
    EXIT_FINDINGS,
    CycleConfig,
    Finding,
    JsonValue,
    ProbeError,
    Rect,
    Reporter,
    RiftWindow,
    RiftWorkspace,
    ServerWindow,
    Step,
    WindowServerState,
    classify,
    cycle_steps,
    finding_json,
    format_finding,
    format_utc,
    frames_match,
    intersect,
    is_hidden,
    observe,
    parse_index_list,
    parse_window_server,
    parse_workspaces,
    restore_switches,
    run_cycle,
    run_snapshot,
    unknown_workspaces,
    visible_parts,
)

MAIN = Rect(0, 0, 3200, 1800)
SIDE = Rect(1600, 1800, 1920, 1080)
DISPLAYS = (MAIN, SIDE)

CHATGPT_PARKED = Rect(-1862, 1768, 3198, 1734)
KITTY_PARKED = Rect(-3197, 1768, 3198, 1734)
RIFT_ACTIVE = Rect(1, 33, 3198, 1734)
RIFT_PARKED_CHATGPT = Rect(1920, 33, 1279, 1734)

MAIN_UUID = "UUID-MAIN"
SIDE_UUID = "UUID-SIDE"
OBSERVED_AT = datetime(2026, 12, 29, 10, 13, 4, 797000, tzinfo=UTC)


def server_window(
    bounds: Rect,
    *,
    number: int = 48500,
    layer: int = 0,
    onscreen: bool = True,
    owner: str = "ChatGPT",
) -> ServerWindow:
    return ServerWindow(
        number=number, bounds=bounds, layer=layer, is_onscreen=onscreen, owner=owner
    )


def rift_window(
    frame: Rect,
    *,
    window_server_id: int | None = 48500,
    app_name: str = "ChatGPT",
    title: str = "",
) -> RiftWindow:
    return RiftWindow(
        app_name=app_name,
        window_server_id=window_server_id,
        frame=frame,
        is_floating=False,
        title=title,
    )


def workspace(
    index: int,
    windows: Sequence[RiftWindow] = (),
    *,
    active: bool,
    focused: bool = False,
    name: str | None = None,
    display_uuid: str = MAIN_UUID,
) -> RiftWorkspace:
    return RiftWorkspace(
        index=index,
        name=str(index + 1) if name is None else name,
        display_uuid=display_uuid,
        is_active=active,
        is_focused=focused,
        windows=tuple(windows),
    )


def classify_one(
    *, active: bool, rift_frame: Rect, real: ServerWindow | None, window_server_id: int | None = 48500
) -> list[Finding]:
    ws = workspace(
        4, [rift_window(rift_frame, window_server_id=window_server_id)], active=active
    )
    server = {} if real is None else {real.number: real}
    return classify([ws], server, DISPLAYS)


def reporter(*, as_json: bool = False) -> tuple[Reporter, io.StringIO, io.StringIO]:
    out, err = io.StringIO(), io.StringIO()
    return Reporter(as_json=as_json, out=out, err=err), out, err


class TestIntersect:
    def test_window_cut_by_display_edge(self) -> None:
        assert intersect(CHATGPT_PARKED, MAIN) == Rect(0, 1768, 1336, 32)

    @pytest.mark.parametrize(
        "other",
        [
            pytest.param(Rect(3200, 0, 100, 100), id="touching-right-edge"),
            pytest.param(Rect(-100, 0, 100, 100), id="touching-left-edge"),
            pytest.param(Rect(0, 1800, 100, 100), id="touching-bottom-edge"),
            pytest.param(Rect(0, -100, 100, 100), id="touching-top-edge"),
            pytest.param(Rect(5000, 5000, 10, 10), id="disjoint"),
        ],
    )
    def test_no_area_in_common_gives_none(self, other: Rect) -> None:
        assert intersect(other, MAIN) is None
        assert intersect(MAIN, other) is None

    def test_contained_rectangle_is_returned_whole(self) -> None:
        inner = Rect(10, 20, 30, 40)
        assert intersect(inner, MAIN) == inner


class TestVisibleParts:
    def test_sliver_on_second_display(self) -> None:
        window = Rect(3519, 2848, 767, 506)
        assert visible_parts(window, DISPLAYS) == (Rect(3519, 2848, 1, 32),)

    def test_window_on_no_display_has_no_parts(self) -> None:
        assert visible_parts(Rect(5000, 5000, 10, 10), DISPLAYS) == ()


class TestIsHidden:
    @pytest.mark.parametrize(
        ("window", "hidden"),
        [
            pytest.param(CHATGPT_PARKED, False, id="chatgpt-1336x32-on-main"),
            pytest.param(KITTY_PARKED, True, id="kitty-1px-wide-on-main"),
            pytest.param(Rect(3519, 2848, 767, 506), True, id="1x32-on-side"),
            pytest.param(Rect(3197, 100, 500, 500), True, id="3px-wide-is-hidden"),
            pytest.param(Rect(3196, 100, 500, 500), False, id="4px-wide-is-shown"),
            pytest.param(Rect(100, 1797, 500, 500), True, id="3px-high-is-hidden"),
            pytest.param(Rect(100, 1796, 500, 500), False, id="4px-high-is-shown"),
            pytest.param(Rect(3199, 1790, 500, 500), False, id="sliver-on-main-body-on-side"),
            pytest.param(Rect(5000, 5000, 100, 100), True, id="on-no-display"),
            pytest.param(Rect(-500, -500, 100, 100), True, id="left-of-all-displays"),
        ],
    )
    def test_hidden_means_at_most_a_3px_sliver_on_every_display(
        self, window: Rect, hidden: bool
    ) -> None:
        assert is_hidden(window, DISPLAYS) is hidden

    def test_no_displays_means_hidden(self) -> None:
        assert is_hidden(Rect(0, 0, 100, 100), ()) is True


class TestFramesMatch:
    @pytest.mark.parametrize(
        ("real", "matches"),
        [
            pytest.param(Rect(1, 33, 3198, 1734), True, id="identical"),
            pytest.param(Rect(2, 34, 3197, 1733), True, id="one-px-inside"),
            pytest.param(Rect(3, 31, 3196, 1738), True, id="two-px-on-edges"),
            pytest.param(Rect(4, 33, 3198, 1734), False, id="left-edge-3px"),
            pytest.param(Rect(1, 33, 3195, 1734), False, id="right-edge-3px"),
            pytest.param(Rect(1, 36, 3198, 1731), False, id="top-edge-3px"),
            pytest.param(Rect(1, 33, 3198, 1737), False, id="bottom-edge-3px"),
        ],
    )
    def test_tolerance_is_two_px_per_edge(self, real: Rect, matches: bool) -> None:
        assert frames_match(RIFT_ACTIVE, real) is matches


class TestClassify:
    def test_inactive_workspace_window_still_exposed_is_not_hidden(self) -> None:
        real = server_window(CHATGPT_PARKED)

        (finding,) = classify_one(active=False, rift_frame=RIFT_PARKED_CHATGPT, real=real)

        assert finding.tag == "NOT_HIDDEN"
        assert finding.check == "hidden"
        assert finding.real_frame == CHATGPT_PARKED
        assert finding.visible == (Rect(0, 1768, 1336, 32),)
        assert finding.reason == "1336x32 px visible on a display"

    @pytest.mark.parametrize(
        ("rift_frame", "real"),
        [
            pytest.param(
                RIFT_PARKED_CHATGPT,
                server_window(KITTY_PARKED),
                id="inactive-parked-at-1px",
            ),
            pytest.param(
                RIFT_PARKED_CHATGPT,
                server_window(CHATGPT_PARKED, onscreen=False),
                id="inactive-exposed-frame-but-not-onscreen",
            ),
            pytest.param(
                RIFT_PARKED_CHATGPT,
                server_window(CHATGPT_PARKED, layer=25),
                id="inactive-exposed-on-other-layer",
            ),
        ],
    )
    def test_inactive_window_without_exposure_gives_nothing(
        self, rift_frame: Rect, real: ServerWindow
    ) -> None:
        assert classify_one(active=False, rift_frame=rift_frame, real=real) == []

    @pytest.mark.parametrize(
        "real_frame",
        [
            pytest.param(Rect(2, 34, 3197, 1733), id="one-px-inside"),
            pytest.param(Rect(3, 33, 3196, 1734), id="two-px-on-an-edge"),
        ],
    )
    def test_active_window_within_tolerance_gives_nothing(self, real_frame: Rect) -> None:
        real = server_window(real_frame)
        assert classify_one(active=True, rift_frame=RIFT_ACTIVE, real=real) == []

    def test_active_window_still_parked_is_not_shown(self) -> None:
        real = server_window(KITTY_PARKED)

        (finding,) = classify_one(active=True, rift_frame=RIFT_ACTIVE, real=real)

        assert finding.tag == "NOT_SHOWN"
        assert finding.check == "shown"
        assert "differs" in finding.reason
        assert "sliver" in finding.reason
        assert "off screen" not in finding.reason
        assert finding.real_frame == KITTY_PARKED
        assert finding.visible == (Rect(0, 1768, 1, 32),)

    def test_active_window_off_by_34px_names_the_delta_only(self) -> None:
        real = server_window(Rect(1, 67, 3198, 1734))

        (finding,) = classify_one(active=True, rift_frame=RIFT_ACTIVE, real=real)

        assert finding.tag == "NOT_SHOWN"
        assert finding.reason == "real frame differs from Rift's by up to 34 px on an edge"

    def test_active_window_three_px_off_is_not_shown(self) -> None:
        real = server_window(Rect(4, 33, 3195, 1734))

        (finding,) = classify_one(active=True, rift_frame=RIFT_ACTIVE, real=real)

        assert finding.reason == "real frame differs from Rift's by up to 3 px on an edge"

    def test_active_window_off_screen_per_window_server(self) -> None:
        real = server_window(RIFT_ACTIVE, onscreen=False)

        (finding,) = classify_one(active=True, rift_frame=RIFT_ACTIVE, real=real)

        assert finding.tag == "NOT_SHOWN"
        assert finding.reason == "WindowServer reports it off screen"

    def test_active_window_with_every_problem_lists_each_reason(self) -> None:
        real = server_window(KITTY_PARKED, onscreen=False)

        (finding,) = classify_one(active=True, rift_frame=RIFT_ACTIVE, real=real)

        reasons = finding.reason.split("; ")
        assert len(reasons) == 3
        assert reasons[0] == "WindowServer reports it off screen"
        assert "differs" in reasons[1]
        assert "sliver" in reasons[2]

    @pytest.mark.parametrize("active", [True, False], ids=["active", "inactive"])
    def test_window_unknown_to_window_server_is_missing(self, active: bool) -> None:
        (finding,) = classify_one(active=active, rift_frame=RIFT_ACTIVE, real=None)

        assert finding.tag == "MISSING"
        assert finding.check == ("shown" if active else "hidden")
        assert finding.real_frame is None
        assert finding.visible == ()

    @pytest.mark.parametrize("active", [True, False], ids=["active", "inactive"])
    def test_rift_window_without_server_id_is_missing(self, active: bool) -> None:
        other = server_window(RIFT_ACTIVE, number=1)

        (finding,) = classify_one(
            active=active, rift_frame=RIFT_ACTIVE, real=other, window_server_id=None
        )

        assert finding.tag == "MISSING"
        assert finding.real_frame is None
        assert "window_server_id" in finding.reason

    @pytest.mark.parametrize("active", [True, False], ids=["active", "inactive"])
    def test_window_on_a_non_zero_layer_is_ignored(self, active: bool) -> None:
        real = server_window(KITTY_PARKED if active else CHATGPT_PARKED, layer=25)

        assert classify_one(active=active, rift_frame=RIFT_ACTIVE, real=real) == []

    def test_findings_follow_workspace_and_window_order(self) -> None:
        shown = workspace(
            0,
            [rift_window(RIFT_ACTIVE, window_server_id=1)],
            active=True,
            focused=True,
        )
        exposed = workspace(
            4,
            [rift_window(RIFT_PARKED_CHATGPT, window_server_id=2)],
            active=False,
            display_uuid=SIDE_UUID,
        )
        server = {
            1: server_window(RIFT_ACTIVE, number=1),
            2: server_window(CHATGPT_PARKED, number=2),
        }

        findings = classify([shown, exposed], server, DISPLAYS)

        assert [(f.tag, f.workspace_index, f.display_uuid) for f in findings] == [
            ("NOT_HIDDEN", 4, SIDE_UUID)
        ]


def chatgpt_finding() -> Finding:
    ws = workspace(
        4,
        [rift_window(RIFT_PARKED_CHATGPT, title="Chat")],
        active=False,
        name="5",
    )
    server = {48500: server_window(CHATGPT_PARKED)}
    (finding,) = classify([ws], server, DISPLAYS)
    return finding


class TestFormatting:
    def test_format_utc_keeps_milliseconds_and_drops_the_zone(self) -> None:
        assert format_utc(OBSERVED_AT) == "2026-12-29 10:13:04.797"

    def test_format_utc_converts_other_zones(self) -> None:
        moment = datetime.fromisoformat("2026-12-29T12:13:04.797+02:00")
        assert format_utc(moment) == "2026-12-29 10:13:04.797"

    def test_not_hidden_line(self) -> None:
        line = format_finding(chatgpt_finding(), OBSERVED_AT, None)

        assert line.startswith(
            '2026-12-29 10:13:04.797 NOT_HIDDEN check=hidden workspace=4:"5"'
        )
        for fragment in (
            'app="ChatGPT"',
            "window_server_id=48500",
            "rift=(1920,33 1279x1734)",
            "real=(-1862,1768 3198x1734)",
            "visible=1336x32@(0,1768)",
        ):
            assert fragment in line
        assert "round=" not in line
        assert "after_switch=" not in line

    def test_line_carries_the_cycle_step(self) -> None:
        line = format_finding(chatgpt_finding(), OBSERVED_AT, Step(2, 1))

        assert "round=2 after_switch=1" in line

    def test_title_with_quotes_and_newline_stays_on_one_line(self) -> None:
        finding = replace(
            chatgpt_finding(),
            window=rift_window(RIFT_PARKED_CHATGPT, title='a "b"\nc'),
        )

        line = format_finding(finding, OBSERVED_AT, None)

        assert "\n" not in line
        assert line.endswith('title="a \\"b\\"\\nc"')

    def test_missing_finding_prints_none_for_frame_and_visible(self) -> None:
        (finding,) = classify_one(active=True, rift_frame=RIFT_ACTIVE, real=None)

        line = format_finding(finding, OBSERVED_AT, None)

        assert "real=none" in line
        assert "visible=none" in line

    def test_json_finding_with_step(self) -> None:
        document = finding_json(chatgpt_finding(), OBSERVED_AT, Step(2, 1))

        assert document["time"] == "2026-12-29 10:13:04.797"
        assert document["tag"] == "NOT_HIDDEN"
        assert document["real_frame"] == {
            "x": -1862,
            "y": 1768,
            "width": 3198,
            "height": 1734,
        }
        assert document["visible"] == [{"x": 0, "y": 1768, "width": 1336, "height": 32}]
        assert document["visible_area"] == 1336 * 32
        assert document["round"] == 2
        assert document["after_switch"] == 1

    def test_json_finding_without_frame_or_step(self) -> None:
        (finding,) = classify_one(active=False, rift_frame=RIFT_ACTIVE, real=None)

        document = finding_json(finding, OBSERVED_AT, None)

        assert document["real_frame"] is None
        assert document["visible"] == []
        assert document["visible_area"] == 0
        assert document["round"] is None
        assert document["after_switch"] is None


def rift_window_json(**overrides: JsonValue) -> dict[str, JsonValue]:
    window: dict[str, JsonValue] = {
        "app_name": "ChatGPT",
        "window_server_id": 48500,
        "frame": {
            "origin": {"x": 1920.0, "y": 33.0},
            "size": {"width": 1279.0, "height": 1734.0},
        },
        "is_floating": False,
        "title": None,
        "pid": 612,
    }
    window.update(overrides)
    return window


def rift_workspace_json(
    window_list: Sequence[JsonValue], /, **overrides: JsonValue
) -> dict[str, JsonValue]:
    ws: dict[str, JsonValue] = {
        "index": 4,
        "name": "5",
        "display_uuid": MAIN_UUID,
        "is_active": False,
        "is_focused": False,
        "layout_mode": "bsp",
        "windows": list(window_list),
    }
    ws.update(overrides)
    return ws


class TestParseWorkspaces:
    def test_reads_the_rift_cli_shape(self) -> None:
        document: JsonValue = [rift_workspace_json([rift_window_json()])]

        (parsed,) = parse_workspaces(document)

        assert parsed == RiftWorkspace(
            index=4,
            name="5",
            display_uuid=MAIN_UUID,
            is_active=False,
            is_focused=False,
            windows=(
                RiftWindow(
                    app_name="ChatGPT",
                    window_server_id=48500,
                    frame=Rect(1920, 33, 1279, 1734),
                    is_floating=False,
                    title="",
                ),
            ),
        )

    def test_null_window_server_id_is_kept_as_none(self) -> None:
        document: JsonValue = [
            rift_workspace_json([rift_window_json(window_server_id=None)])
        ]

        (parsed,) = parse_workspaces(document)

        assert parsed.windows[0].window_server_id is None

    def test_title_is_read_when_present(self) -> None:
        document: JsonValue = [rift_workspace_json([rift_window_json(title="Chat")])]

        (parsed,) = parse_workspaces(document)

        assert parsed.windows[0].title == "Chat"

    def test_no_workspaces_is_an_empty_tuple(self) -> None:
        assert parse_workspaces([]) == ()

    @pytest.mark.parametrize(
        "document",
        [
            pytest.param({"workspaces": []}, id="object-instead-of-array"),
            pytest.param("workspaces", id="string"),
            pytest.param(None, id="null"),
            pytest.param([[]], id="workspace-is-not-an-object"),
            pytest.param([rift_workspace_json([], windows=None)], id="windows-null"),
            pytest.param([rift_workspace_json([], is_active="yes")], id="is-active-text"),
            pytest.param([rift_workspace_json([], index="4")], id="index-text"),
            pytest.param(
                [rift_workspace_json([rift_window_json(window_server_id=True)])],
                id="window-server-id-boolean",
            ),
            pytest.param(
                [rift_workspace_json([rift_window_json(window_server_id="48500")])],
                id="window-server-id-text",
            ),
            pytest.param(
                [rift_workspace_json([rift_window_json(is_floating=None)])],
                id="is-floating-null",
            ),
            pytest.param(
                [rift_workspace_json([rift_window_json(title=5)])], id="title-number"
            ),
            pytest.param(
                [rift_workspace_json([rift_window_json(frame={"origin": {"x": 1, "y": 2}})])],
                id="frame-without-size",
            ),
            pytest.param(
                [
                    rift_workspace_json(
                        [
                            rift_window_json(
                                frame={
                                    "origin": {"x": "1", "y": 2},
                                    "size": {"width": 3, "height": 4},
                                }
                            )
                        ]
                    )
                ],
                id="frame-number-as-text",
            ),
            pytest.param(
                [
                    rift_workspace_json(
                        [
                            rift_window_json(
                                frame={
                                    "origin": {"x": True, "y": 2},
                                    "size": {"width": 3, "height": 4},
                                }
                            )
                        ]
                    )
                ],
                id="frame-number-as-boolean",
            ),
        ],
    )
    def test_malformed_document_raises_probe_error(self, document: JsonValue) -> None:
        with pytest.raises(ProbeError):
            parse_workspaces(document)


def window_server_json(**overrides: JsonValue) -> dict[str, JsonValue]:
    document: dict[str, JsonValue] = {
        "observed_at": "2026-12-29T10:13:04.797Z",
        "windows": [
            {
                "number": 48500,
                "layer": 0,
                "onscreen": True,
                "owner": "ChatGPT",
                "bounds": {"X": -1862, "Y": 1768, "Width": 3198, "Height": 1734},
            },
            {
                "number": 7,
                "layer": 25,
                "onscreen": False,
                "owner": "",
                "bounds": {"X": 0.5, "Y": 0, "Width": 10, "Height": 20},
            },
        ],
        "displays": [
            {"id": 1, "x": 0, "y": 0, "width": 3200, "height": 1800},
            {"id": 2, "x": 1600, "y": 1800, "width": 1920, "height": 1080},
        ],
        "active_display_count": 2,
    }
    document.update(overrides)
    return document


class TestParseWindowServer:
    def test_reads_windows_displays_and_count(self) -> None:
        state = parse_window_server(window_server_json())

        assert state.displays == DISPLAYS
        assert state.active_display_count == 2
        assert state.windows == {
            48500: ServerWindow(
                number=48500,
                bounds=CHATGPT_PARKED,
                layer=0,
                is_onscreen=True,
                owner="ChatGPT",
            ),
            7: ServerWindow(
                number=7,
                bounds=Rect(0.5, 0, 10, 20),
                layer=25,
                is_onscreen=False,
                owner="",
            ),
        }

    def test_z_suffix_is_read_as_utc(self) -> None:
        state = parse_window_server(window_server_json())

        assert state.observed_at == OBSERVED_AT
        assert state.observed_at.utcoffset() == UTC.utcoffset(None)

    def test_offset_timestamp_is_converted_to_utc(self) -> None:
        state = parse_window_server(
            window_server_json(observed_at="2026-12-29T12:13:04.797+02:00")
        )

        assert state.observed_at == OBSERVED_AT

    @pytest.mark.parametrize(
        "document",
        [
            pytest.param(window_server_json(observed_at="yesterday"), id="bad-timestamp"),
            pytest.param(window_server_json(observed_at=5), id="timestamp-number"),
            pytest.param(window_server_json(windows=None), id="windows-null"),
            pytest.param(window_server_json(displays="two"), id="displays-text"),
            pytest.param(
                window_server_json(active_display_count="2"), id="display-count-text"
            ),
            pytest.param(
                window_server_json(
                    windows=[
                        {
                            "number": 1,
                            "layer": 0,
                            "onscreen": True,
                            "owner": "x",
                            "bounds": {"X": 0, "Y": 0, "Width": 1},
                        }
                    ]
                ),
                id="bounds-without-height",
            ),
            pytest.param(
                window_server_json(
                    windows=[
                        {
                            "number": 1,
                            "layer": 0,
                            "onscreen": 1,
                            "owner": "x",
                            "bounds": {"X": 0, "Y": 0, "Width": 1, "Height": 1},
                        }
                    ]
                ),
                id="onscreen-not-a-boolean",
            ),
            pytest.param(
                window_server_json(displays=[{"x": 0, "y": 0, "width": 1}]),
                id="display-without-height",
            ),
            pytest.param([], id="array-instead-of-object"),
        ],
    )
    def test_malformed_document_raises_probe_error(self, document: JsonValue) -> None:
        with pytest.raises(ProbeError):
            parse_window_server(document)


class TestParseIndexList:
    @pytest.mark.parametrize(
        ("text", "indexes"),
        [
            pytest.param("1,2,5", (1, 2, 5), id="plain"),
            pytest.param(" 0 , 8 ", (0, 8), id="spaces"),
            pytest.param("3", (3,), id="single"),
            pytest.param("4,1,4", (4, 1, 4), id="order-and-repeats-kept"),
        ],
    )
    def test_reads_comma_separated_indexes(
        self, text: str, indexes: tuple[int, ...]
    ) -> None:
        assert parse_index_list(text) == indexes

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("", id="empty"),
            pytest.param(" , ", id="only-separators"),
            pytest.param("-1", id="negative"),
            pytest.param("1,-2", id="one-negative"),
            pytest.param("a", id="letters"),
            pytest.param("1.5", id="decimal"),
            pytest.param("1;2", id="wrong-separator"),
        ],
    )
    def test_rejects_anything_else(self, text: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            parse_index_list(text)


class TestCycleSteps:
    @pytest.mark.parametrize(
        ("workspaces", "rounds", "steps"),
        [
            pytest.param(
                (1, 4),
                2,
                [Step(1, 1), Step(1, 4), Step(2, 1), Step(2, 4)],
                id="two-rounds",
            ),
            pytest.param((7,), 3, [Step(1, 7), Step(2, 7), Step(3, 7)], id="single-workspace"),
            pytest.param((1, 4), 0, [], id="no-rounds"),
            pytest.param((), 2, [], id="no-workspaces"),
        ],
    )
    def test_each_round_visits_every_workspace_in_order(
        self, workspaces: tuple[int, ...], rounds: int, steps: list[Step]
    ) -> None:
        assert cycle_steps(workspaces, rounds) == steps


class TestUnknownWorkspaces:
    def test_lists_missing_indexes_sorted_and_once(self) -> None:
        known = [workspace(0, active=True), workspace(4, active=False)]

        assert unknown_workspaces([9, 4, 7, 9, 0], known) == [7, 9]

    def test_all_known_gives_empty(self) -> None:
        known = [workspace(0, active=True), workspace(4, active=False)]

        assert unknown_workspaces([0, 4], known) == []


def start_layout() -> tuple[RiftWorkspace, ...]:
    return (
        workspace(0, active=False),
        workspace(1, active=True, focused=True, display_uuid=MAIN_UUID),
        workspace(4, active=False),
        workspace(5, active=False, display_uuid=SIDE_UUID),
        workspace(8, active=True, display_uuid=SIDE_UUID),
    )


class TestRestoreSwitches:
    def test_moved_on_both_displays_restores_side_then_focus(self) -> None:
        current = (
            workspace(0, active=False),
            workspace(1, active=False),
            workspace(4, active=True),
            workspace(5, active=True, focused=True, display_uuid=SIDE_UUID),
            workspace(8, active=False, display_uuid=SIDE_UUID),
        )

        assert restore_switches(start_layout(), current) == [8, 1]

    def test_unchanged_state_needs_no_switch(self) -> None:
        assert restore_switches(start_layout(), start_layout()) == []

    def test_unknown_current_state_switches_back_blindly(self) -> None:
        assert restore_switches(start_layout(), ()) == [8, 1]

    def test_only_focus_moved_restores_only_focus(self) -> None:
        current = (
            workspace(1, active=True, display_uuid=MAIN_UUID),
            workspace(8, active=True, focused=True, display_uuid=SIDE_UUID),
        )

        assert restore_switches(start_layout(), current) == [1]

    def test_only_main_display_workspace_changed_restores_focus_workspace(self) -> None:
        current = (
            workspace(1, active=False),
            workspace(4, active=True, focused=True),
            workspace(8, active=True, display_uuid=SIDE_UUID),
        )

        assert restore_switches(start_layout(), current) == [1]


class FakeBackend:
    """Rift and WindowServer stand-in: a switch makes the target the display's
    active workspace and the focused one; WindowServer state is static."""

    def __init__(
        self,
        workspaces: tuple[RiftWorkspace, ...],
        server: WindowServerState,
        *,
        failing_switches: frozenset[int] = frozenset(),
        failing_reads: frozenset[int] = frozenset(),
    ) -> None:
        self.workspaces = workspaces
        self.server = server
        self.failing_switches = failing_switches
        self.failing_reads = failing_reads
        self.reads = 0
        self.switches: list[int] = []
        self.sleeps: list[int] = []

    def rift_workspaces(self) -> tuple[RiftWorkspace, ...]:
        self.reads += 1
        if self.reads in self.failing_reads:
            raise ProbeError("rift-cli unreadable")
        return self.workspaces

    def window_server(self) -> WindowServerState:
        return self.server

    def switch_workspace(self, index: int) -> None:
        self.switches.append(index)
        if index in self.failing_switches:
            raise ProbeError(f"switch to {index} refused")
        target = next(ws for ws in self.workspaces if ws.index == index)
        self.workspaces = tuple(
            replace(
                ws,
                is_active=(
                    ws.index == index
                    if ws.display_uuid == target.display_uuid
                    else ws.is_active
                ),
                is_focused=ws.index == index,
            )
            for ws in self.workspaces
        )

    def sleep_ms(self, milliseconds: int) -> None:
        self.sleeps.append(milliseconds)

    def focused_index(self) -> int | None:
        return next((ws.index for ws in self.workspaces if ws.is_focused), None)

    def active_indexes(self) -> set[int]:
        return {ws.index for ws in self.workspaces if ws.is_active}


def server_state(
    windows: Sequence[ServerWindow] = (), *, active_display_count: int = 2
) -> WindowServerState:
    return WindowServerState(
        observed_at=OBSERVED_AT,
        windows={w.number: w for w in windows},
        displays=DISPLAYS,
        active_display_count=active_display_count,
    )


def cycle_layout(parked_window: bool = False) -> tuple[RiftWorkspace, ...]:
    windows = [rift_window(RIFT_ACTIVE)] if parked_window else []
    return (
        workspace(0, active=False),
        workspace(1, active=True, focused=True),
        workspace(4, windows, active=False),
        workspace(8, active=True, display_uuid=SIDE_UUID),
    )


def cycle_config(
    workspaces: tuple[int, ...] = (0, 4),
    *,
    rounds: int = 2,
    delay_ms: int = 300,
    settle_ms: int = 400,
    stop_on_finding: bool = False,
) -> CycleConfig:
    return CycleConfig(
        workspaces=workspaces,
        rounds=rounds,
        delay_ms=delay_ms,
        settle_ms=settle_ms,
        stop_on_finding=stop_on_finding,
    )


class TestRunCycle:
    def test_switches_every_step_then_restores_focus(self) -> None:
        backend = FakeBackend(cycle_layout(), server_state())
        out_reporter, _, _ = reporter()

        code = run_cycle(backend, cycle_config(), out_reporter)

        assert code == EXIT_CLEAN
        assert backend.switches == [0, 4, 0, 4, 1]
        assert backend.focused_index() == 1
        assert backend.active_indexes() == {1, 8}

    def test_settles_after_each_switch_and_pauses_only_between_switches(self) -> None:
        backend = FakeBackend(cycle_layout(), server_state())
        out_reporter, _, _ = reporter()

        run_cycle(backend, cycle_config(), out_reporter)

        assert backend.sleeps == [400, 300, 400, 300, 400, 300, 400]

    def test_unknown_workspace_fails_before_any_switch(self) -> None:
        backend = FakeBackend(cycle_layout(), server_state())
        out_reporter, _, _ = reporter()

        with pytest.raises(ProbeError, match=r"\[9\]"):
            run_cycle(backend, cycle_config((0, 9)), out_reporter)

        assert backend.switches == []
        assert backend.sleeps == []

    def test_failed_switch_propagates_and_focus_is_still_restored(self) -> None:
        backend = FakeBackend(
            cycle_layout(), server_state(), failing_switches=frozenset({4})
        )
        out_reporter, _, _ = reporter()

        with pytest.raises(ProbeError, match="switch to 4 refused"):
            run_cycle(backend, cycle_config(), out_reporter)

        assert backend.switches == [0, 4, 1]
        assert backend.focused_index() == 1

    def test_unreadable_state_at_restore_switches_back_blindly(self) -> None:
        backend = FakeBackend(
            cycle_layout(), server_state(), failing_reads=frozenset({3})
        )
        out_reporter, _, err = reporter()

        run_cycle(backend, cycle_config((0,), rounds=1), out_reporter)

        assert backend.switches == [0, 8, 1]
        assert "blindly" in err.getvalue()
        assert backend.focused_index() == 1

    def test_findings_carry_their_step_and_set_the_exit_code(self) -> None:
        parked = server_state([server_window(CHATGPT_PARKED)])
        backend = FakeBackend(cycle_layout(parked_window=True), parked)
        out_reporter, out, _ = reporter()

        code = run_cycle(backend, cycle_config(rounds=1), out_reporter)

        lines = out.getvalue().splitlines()
        assert code == EXIT_FINDINGS
        assert len(lines) == 2
        assert " NOT_HIDDEN " in lines[0]
        assert "round=1 after_switch=0" in lines[0]
        assert " NOT_SHOWN " in lines[1]
        assert "round=1 after_switch=4" in lines[1]

    def test_stop_on_finding_stops_at_the_first_one_and_still_restores(self) -> None:
        parked = server_state([server_window(CHATGPT_PARKED)])
        backend = FakeBackend(cycle_layout(parked_window=True), parked)
        out_reporter, out, _ = reporter()

        code = run_cycle(
            backend, cycle_config(stop_on_finding=True), out_reporter
        )

        assert code == EXIT_FINDINGS
        assert len(out.getvalue().splitlines()) == 1
        assert backend.switches == [0, 1]
        assert backend.focused_index() == 1

    def test_json_mode_writes_one_json_object_per_finding(self) -> None:
        parked = server_state([server_window(CHATGPT_PARKED)])
        backend = FakeBackend(cycle_layout(parked_window=True), parked)
        out_reporter, out, _ = reporter(as_json=True)

        run_cycle(backend, cycle_config(rounds=1), out_reporter)

        documents = [json.loads(line) for line in out.getvalue().splitlines()]
        assert [(d["tag"], d["round"], d["after_switch"]) for d in documents] == [
            ("NOT_HIDDEN", 1, 0),
            ("NOT_SHOWN", 1, 4),
        ]


class TestObserveAndSnapshot:
    def test_no_displays_is_an_error(self) -> None:
        state = replace(server_state(), displays=(), active_display_count=0)
        backend = FakeBackend(cycle_layout(), state)
        out_reporter, _, _ = reporter()

        with pytest.raises(ProbeError):
            observe(backend, out_reporter)

    def test_display_count_disagreement_warns_but_goes_on(self) -> None:
        backend = FakeBackend(cycle_layout(), server_state(active_display_count=1))
        out_reporter, _, err = reporter()

        observation = observe(backend, out_reporter)

        assert "warning" in err.getvalue()
        assert observation.findings == []

    def test_matching_display_count_does_not_warn(self) -> None:
        backend = FakeBackend(cycle_layout(), server_state())
        out_reporter, _, err = reporter()

        observe(backend, out_reporter)

        assert "warning" not in err.getvalue()

    def test_clean_snapshot_exits_zero_with_no_output(self) -> None:
        backend = FakeBackend(cycle_layout(), server_state())
        out_reporter, out, _ = reporter()

        assert run_snapshot(backend, out_reporter) == EXIT_CLEAN
        assert out.getvalue() == ""

    def test_snapshot_with_a_finding_exits_one_and_prints_it(self) -> None:
        parked = server_state([server_window(CHATGPT_PARKED)])
        backend = FakeBackend(cycle_layout(parked_window=True), parked)
        out_reporter, out, _ = reporter()

        assert run_snapshot(backend, out_reporter) == EXIT_FINDINGS
        (line,) = out.getvalue().splitlines()
        assert " NOT_HIDDEN " in line
        assert "round=" not in line
        assert backend.switches == []
