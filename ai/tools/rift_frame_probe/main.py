# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Check that the windows Rift places are where Rift says they are.

Compares `rift-cli query workspaces` with WindowServer's own window list
(CGWindowListCopyWindowInfo, read through `osascript -l JavaScript`):

- NOT_SHOWN: a window of an active workspace whose real frame differs from
  Rift's by more than 2 px on an edge, or that shows no more than a 3 px
  sliver on any display, or that WindowServer reports off screen.
- NOT_HIDDEN: a window of an inactive workspace that shows more than a 3 px
  sliver (in both width and height) on some display.
- MISSING: a window Rift lists that WindowServer does not know.

Display bounds come from CGDisplayBounds for the display id of each NSScreen
(global, top-left origin, the space of kCGWindowBounds and Rift's frames);
CGGetActiveDisplayList is only used to count displays as a cross-check.

Run:   uv run ai/tools/rift_frame_probe/main.py snapshot [--json]
       uv run ai/tools/rift_frame_probe/main.py cycle --workspaces 0,1,4 \
           --rounds 5 --delay-ms 300 [--settle-ms 400] [--stop-on-finding] [--json]
Test:  uv run --with pytest pytest ai/tools/rift_frame_probe
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal, Protocol, TextIO

type JsonValue = (
    None | bool | int | float | str | Sequence[JsonValue] | Mapping[str, JsonValue]
)
type Tag = Literal["NOT_SHOWN", "NOT_HIDDEN", "MISSING"]

EDGE_TOLERANCE_PX: Final = 2.0
VISIBLE_THRESHOLD_PX: Final = 3.0
DEFAULT_SETTLE_MS: Final = 400
RIFT_TIMEOUT_S: Final = 10.0
OSASCRIPT_TIMEOUT_S: Final = 20.0

EXIT_CLEAN: Final = 0
EXIT_FINDINGS: Final = 1
EXIT_ERROR: Final = 2
EXIT_INTERRUPTED: Final = 130

WINDOW_SERVER_JXA: Final = """
ObjC.import("CoreGraphics");
ObjC.import("AppKit");
const observedAt = new Date().toISOString();
const windows = ObjC.deepUnwrap(ObjC.castRefToObject($.CGWindowListCopyWindowInfo(0, 0))).map(w => ({
  number: w.kCGWindowNumber,
  layer: w.kCGWindowLayer,
  onscreen: w.kCGWindowIsOnscreen === true,
  owner: w.kCGWindowOwnerName || "",
  bounds: w.kCGWindowBounds,
}));
const activeCount = Ref();
$.CGGetActiveDisplayList(0, null, activeCount);
const displays = $.NSScreen.screens.js.map(s => {
  const id = s.deviceDescription.objectForKey($("NSScreenNumber")).unsignedIntValue;
  const b = $.CGDisplayBounds(id);
  return {id: id, x: b.origin.x, y: b.origin.y, width: b.size.width, height: b.size.height};
});
JSON.stringify({
  observed_at: observedAt,
  windows: windows,
  displays: displays,
  active_display_count: activeCount[0],
});
"""


class ProbeError(Exception):
    pass


def _num(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:.1f}"


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float

    @property
    def max_x(self) -> float:
        return self.x + self.width

    @property
    def max_y(self) -> float:
        return self.y + self.height

    @property
    def area(self) -> float:
        return self.width * self.height

    def __str__(self) -> str:
        return f"({_num(self.x)},{_num(self.y)} {_num(self.width)}x{_num(self.height)})"

    def to_json(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


def intersect(a: Rect, b: Rect) -> Rect | None:
    left = max(a.x, b.x)
    top = max(a.y, b.y)
    right = min(a.max_x, b.max_x)
    bottom = min(a.max_y, b.max_y)
    if right <= left or bottom <= top:
        return None
    return Rect(left, top, right - left, bottom - top)


def visible_parts(window: Rect, displays: Sequence[Rect]) -> tuple[Rect, ...]:
    return tuple(
        part for display in displays if (part := intersect(window, display)) is not None
    )


def is_sliver(part: Rect) -> bool:
    return part.width <= VISIBLE_THRESHOLD_PX or part.height <= VISIBLE_THRESHOLD_PX


def is_hidden(window: Rect, displays: Sequence[Rect]) -> bool:
    return all(is_sliver(part) for part in visible_parts(window, displays))


def max_edge_delta(a: Rect, b: Rect) -> float:
    return max(
        abs(a.x - b.x), abs(a.y - b.y), abs(a.max_x - b.max_x), abs(a.max_y - b.max_y)
    )


def frames_match(a: Rect, b: Rect, tolerance: float = EDGE_TOLERANCE_PX) -> bool:
    return max_edge_delta(a, b) <= tolerance


@dataclass(frozen=True)
class RiftWindow:
    app_name: str
    window_server_id: int | None
    frame: Rect
    is_floating: bool
    title: str


@dataclass(frozen=True)
class RiftWorkspace:
    index: int
    name: str
    display_uuid: str
    is_active: bool
    is_focused: bool
    windows: tuple[RiftWindow, ...]


@dataclass(frozen=True)
class ServerWindow:
    number: int
    bounds: Rect
    layer: int
    is_onscreen: bool
    owner: str


@dataclass(frozen=True)
class WindowServerState:
    observed_at: datetime
    windows: Mapping[int, ServerWindow]
    displays: tuple[Rect, ...]
    active_display_count: int


@dataclass(frozen=True)
class Finding:
    tag: Tag
    check: Literal["shown", "hidden"]
    reason: str
    workspace_index: int
    workspace_name: str
    display_uuid: str
    window: RiftWindow
    real_frame: Rect | None
    visible: tuple[Rect, ...]


def shown_problems(
    rift_frame: Rect, real: ServerWindow, displays: Sequence[Rect]
) -> list[str]:
    problems: list[str] = []
    if not real.is_onscreen:
        problems.append("WindowServer reports it off screen")
    delta = max_edge_delta(rift_frame, real.bounds)
    if delta > EDGE_TOLERANCE_PX:
        problems.append(
            f"real frame differs from Rift's by up to {_num(delta)} px on an edge"
        )
    if is_hidden(real.bounds, displays):
        problems.append(
            f"no more than a {_num(VISIBLE_THRESHOLD_PX)} px sliver on any display"
        )
    return problems


def classify_window(
    workspace: RiftWorkspace,
    window: RiftWindow,
    server: Mapping[int, ServerWindow],
    displays: Sequence[Rect],
) -> Finding | None:
    check: Literal["shown", "hidden"] = "shown" if workspace.is_active else "hidden"

    def finding(tag: Tag, reason: str, real: ServerWindow | None) -> Finding:
        return Finding(
            tag=tag,
            check=check,
            reason=reason,
            workspace_index=workspace.index,
            workspace_name=workspace.name,
            display_uuid=workspace.display_uuid,
            window=window,
            real_frame=None if real is None else real.bounds,
            visible=() if real is None else visible_parts(real.bounds, displays),
        )

    if window.window_server_id is None:
        return finding("MISSING", "Rift gives no window_server_id", None)
    real = server.get(window.window_server_id)
    if real is None:
        return finding("MISSING", "WindowServer does not know this window", None)
    if real.layer != 0:
        return None

    if workspace.is_active:
        problems = shown_problems(window.frame, real, displays)
        return finding("NOT_SHOWN", "; ".join(problems), real) if problems else None

    if not real.is_onscreen:
        return None
    exposed = [
        part for part in visible_parts(real.bounds, displays) if not is_sliver(part)
    ]
    if not exposed:
        return None
    largest = max(exposed, key=lambda part: part.area)
    return finding(
        "NOT_HIDDEN",
        f"{_num(largest.width)}x{_num(largest.height)} px visible on a display",
        real,
    )


def classify(
    workspaces: Sequence[RiftWorkspace],
    server: Mapping[int, ServerWindow],
    displays: Sequence[Rect],
) -> list[Finding]:
    return [
        finding
        for workspace in workspaces
        for window in workspace.windows
        if (finding := classify_window(workspace, window, server, displays)) is not None
    ]


def _number(value: JsonValue, what: str) -> float:
    match value:
        case bool():
            raise ProbeError(f"expected a number for {what}, got a boolean")
        case int() | float():
            return float(value)
        case _:
            raise ProbeError(f"expected a number for {what}, got {value!r}")


def _optional_str(value: JsonValue, what: str) -> str:
    match value:
        case None:
            return ""
        case str():
            return value
        case _:
            raise ProbeError(f"expected a string for {what}, got {value!r}")


def _list(value: JsonValue, what: str) -> Sequence[JsonValue]:
    match value:
        case [*items]:
            return items
        case _:
            raise ProbeError(f"expected an array for {what}")


def parse_rift_point(value: JsonValue) -> tuple[float, float]:
    match value:
        case {"x": x, "y": y}:
            return _number(x, "frame.origin.x"), _number(y, "frame.origin.y")
        case _:
            raise ProbeError("expected frame.origin with x and y")


def parse_rift_size(value: JsonValue) -> tuple[float, float]:
    match value:
        case {"width": width, "height": height}:
            return _number(width, "frame.size.width"), _number(
                height, "frame.size.height"
            )
        case _:
            raise ProbeError("expected frame.size with width and height")


def parse_rift_frame(value: JsonValue) -> Rect:
    match value:
        case {"origin": origin, "size": size}:
            x, y = parse_rift_point(origin)
            width, height = parse_rift_size(size)
            return Rect(x, y, width, height)
        case _:
            raise ProbeError("expected a frame with origin and size")


def parse_window_server_id(value: JsonValue) -> int | None:
    match value:
        case bool():
            raise ProbeError(
                "expected an integer or null window_server_id, got a boolean"
            )
        case int() | None:
            return value
        case _:
            raise ProbeError(
                f"expected an integer or null window_server_id, got {value!r}"
            )


def parse_rift_window(value: JsonValue) -> RiftWindow:
    match value:
        case {
            "app_name": app_name,
            "window_server_id": window_server_id,
            "frame": frame,
            "is_floating": bool(floating),
            **rest,
        }:
            return RiftWindow(
                app_name=_optional_str(app_name, "app_name"),
                window_server_id=parse_window_server_id(window_server_id),
                frame=parse_rift_frame(frame),
                is_floating=floating,
                title=_optional_str(rest.get("title"), "title"),
            )
        case _:
            raise ProbeError(
                "expected a Rift window with app_name, window_server_id, frame and is_floating"
            )


def parse_rift_workspace(value: JsonValue) -> RiftWorkspace:
    match value:
        case {
            "index": int(index),
            "name": name,
            "display_uuid": display_uuid,
            "is_active": bool(is_active),
            "is_focused": bool(is_focused),
            "windows": windows,
        }:
            return RiftWorkspace(
                index=index,
                name=_optional_str(name, "workspace name"),
                display_uuid=_optional_str(display_uuid, "display_uuid"),
                is_active=is_active,
                is_focused=is_focused,
                windows=tuple(
                    parse_rift_window(item) for item in _list(windows, "windows")
                ),
            )
        case _:
            raise ProbeError(
                "expected a Rift workspace with index, name, display_uuid, is_active,"
                " is_focused and windows"
            )


def parse_workspaces(document: JsonValue) -> tuple[RiftWorkspace, ...]:
    return tuple(
        parse_rift_workspace(item) for item in _list(document, "Rift workspaces")
    )


def parse_server_bounds(value: JsonValue) -> Rect:
    match value:
        case {"X": x, "Y": y, "Width": width, "Height": height}:
            return Rect(
                _number(x, "kCGWindowBounds.X"),
                _number(y, "kCGWindowBounds.Y"),
                _number(width, "kCGWindowBounds.Width"),
                _number(height, "kCGWindowBounds.Height"),
            )
        case _:
            raise ProbeError("expected kCGWindowBounds with X, Y, Width and Height")


def parse_server_window(value: JsonValue) -> ServerWindow:
    match value:
        case {
            "number": int(number),
            "layer": int(layer),
            "onscreen": bool(onscreen),
            "owner": owner,
            "bounds": bounds,
        }:
            return ServerWindow(
                number=number,
                bounds=parse_server_bounds(bounds),
                layer=layer,
                is_onscreen=onscreen,
                owner=_optional_str(owner, "kCGWindowOwnerName"),
            )
        case _:
            raise ProbeError(
                "expected a WindowServer window with number, layer, onscreen, owner and bounds"
            )


def parse_display(value: JsonValue) -> Rect:
    match value:
        case {"x": x, "y": y, "width": width, "height": height}:
            return Rect(
                _number(x, "display x"),
                _number(y, "display y"),
                _number(width, "display width"),
                _number(height, "display height"),
            )
        case _:
            raise ProbeError("expected a display with x, y, width and height")


def parse_window_server(document: JsonValue) -> WindowServerState:
    match document:
        case {
            "observed_at": str(observed_at),
            "windows": windows,
            "displays": displays,
            "active_display_count": int(active_display_count),
        }:
            try:
                observed = datetime.fromisoformat(observed_at).astimezone(UTC)
            except ValueError as err:
                raise ProbeError(f"unreadable observed_at {observed_at!r}") from err
            server_windows = (
                parse_server_window(item) for item in _list(windows, "windows")
            )
            return WindowServerState(
                observed_at=observed,
                windows={window.number: window for window in server_windows},
                displays=tuple(
                    parse_display(item) for item in _list(displays, "displays")
                ),
                active_display_count=active_display_count,
            )
        case _:
            raise ProbeError(
                "expected WindowServer output with observed_at, windows, displays and"
                " active_display_count"
            )


def format_utc(moment: datetime) -> str:
    utc = moment.astimezone(UTC)
    return f"{utc:%Y-%m-%d %H:%M:%S}.{utc.microsecond // 1000:03d}"


def describe_visible(parts: Sequence[Rect]) -> str:
    if not parts:
        return "none"
    return "+".join(
        f"{_num(part.width)}x{_num(part.height)}@({_num(part.x)},{_num(part.y)})"
        for part in parts
    )


@dataclass(frozen=True)
class Step:
    round: int
    workspace_index: int


def format_finding(finding: Finding, observed_at: datetime, step: Step | None) -> str:
    fields = [
        format_utc(observed_at),
        finding.tag,
        f"check={finding.check}",
        f"workspace={finding.workspace_index}:{json.dumps(finding.workspace_name)}",
        f"app={json.dumps(finding.window.app_name)}",
        f"window_server_id={finding.window.window_server_id}",
        f"rift={finding.window.frame}",
        f"real={finding.real_frame if finding.real_frame is not None else 'none'}",
        f"visible={describe_visible(finding.visible)}",
        f"reason={json.dumps(finding.reason)}",
    ]
    if step is not None:
        fields += [f"round={step.round}", f"after_switch={step.workspace_index}"]
    fields.append(f"title={json.dumps(finding.window.title)}")
    return " ".join(fields)


def finding_json(
    finding: Finding, observed_at: datetime, step: Step | None
) -> dict[str, JsonValue]:
    return {
        "time": format_utc(observed_at),
        "tag": finding.tag,
        "check": finding.check,
        "reason": finding.reason,
        "workspace_index": finding.workspace_index,
        "workspace_name": finding.workspace_name,
        "display_uuid": finding.display_uuid,
        "app_name": finding.window.app_name,
        "window_server_id": finding.window.window_server_id,
        "title": finding.window.title,
        "is_floating": finding.window.is_floating,
        "rift_frame": finding.window.frame.to_json(),
        "real_frame": None
        if finding.real_frame is None
        else finding.real_frame.to_json(),
        "visible": [part.to_json() for part in finding.visible],
        "visible_area": sum(part.area for part in finding.visible),
        "round": None if step is None else step.round,
        "after_switch": None if step is None else step.workspace_index,
    }


def cycle_steps(workspaces: Sequence[int], rounds: int) -> list[Step]:
    return [
        Step(round_number, index)
        for round_number in range(1, rounds + 1)
        for index in workspaces
    ]


def unknown_workspaces(
    wanted: Sequence[int], workspaces: Sequence[RiftWorkspace]
) -> list[int]:
    known = {workspace.index for workspace in workspaces}
    return sorted(set(wanted) - known)


def restore_switches(
    start: Sequence[RiftWorkspace], current: Sequence[RiftWorkspace]
) -> list[int]:
    current_active = {ws.display_uuid: ws.index for ws in current if ws.is_active}
    current_focused = next((ws.index for ws in current if ws.is_focused), None)
    switches = [
        ws.index
        for ws in start
        if ws.is_active
        and not ws.is_focused
        and current_active.get(ws.display_uuid) != ws.index
    ]
    start_focused = next((ws.index for ws in start if ws.is_focused), None)
    if start_focused is not None and (switches or current_focused != start_focused):
        switches.append(start_focused)
    return switches


@dataclass(frozen=True)
class Observation:
    observed_at: datetime
    findings: list[Finding]
    workspaces: tuple[RiftWorkspace, ...]
    window_server: WindowServerState


class Backend(Protocol):
    def rift_workspaces(self) -> tuple[RiftWorkspace, ...]: ...

    def window_server(self) -> WindowServerState: ...

    def switch_workspace(self, index: int) -> None: ...

    def sleep_ms(self, milliseconds: int) -> None: ...


def _run(args: Sequence[str], timeout: float, stdin: str | None = None) -> str:
    try:
        completed = subprocess.run(
            list(args),
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as err:
        raise ProbeError(f"{args[0]} did not answer within {timeout:g} s") from err
    except OSError as err:
        raise ProbeError(f"cannot run {args[0]}: {err}") from err
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise ProbeError(
            f"{' '.join(args)} exited with {completed.returncode}: {detail}"
        )
    return completed.stdout


def _load_json(text: str, source: str) -> JsonValue:
    try:
        document: JsonValue = json.loads(text)
    except json.JSONDecodeError as err:
        raise ProbeError(f"{source} printed something that is not JSON: {err}") from err
    return document


@dataclass(frozen=True)
class LiveBackend:
    rift_cli: str

    def rift_workspaces(self) -> tuple[RiftWorkspace, ...]:
        output = _run([self.rift_cli, "query", "workspaces"], RIFT_TIMEOUT_S)
        return parse_workspaces(_load_json(output, "rift-cli query workspaces"))

    def window_server(self) -> WindowServerState:
        output = _run(
            ["osascript", "-l", "JavaScript", "-"],
            OSASCRIPT_TIMEOUT_S,
            WINDOW_SERVER_JXA,
        )
        return parse_window_server(_load_json(output, "osascript"))

    def switch_workspace(self, index: int) -> None:
        _run(
            [self.rift_cli, "execute", "workspace", "switch", str(index)],
            RIFT_TIMEOUT_S,
        )

    def sleep_ms(self, milliseconds: int) -> None:
        time.sleep(milliseconds / 1000)


def find_rift_cli(environ: Mapping[str, str]) -> str:
    configured = environ.get("RIFT_CLI", "")
    if configured:
        return configured
    on_path = shutil.which("rift-cli")
    if on_path is not None:
        return on_path
    fallback = Path.home() / ".local" / "bin" / "rift-cli"
    if fallback.exists():
        return str(fallback)
    raise ProbeError(
        "rift-cli not found: set RIFT_CLI, put it on PATH or install ~/.local/bin/rift-cli"
    )


@dataclass(frozen=True)
class Reporter:
    as_json: bool
    out: TextIO
    err: TextIO

    def note(self, text: str) -> None:
        print(f"{format_utc(datetime.now(UTC))} {text}", file=self.err, flush=True)

    def findings(self, observation: Observation, step: Step | None) -> None:
        for finding in observation.findings:
            if self.as_json:
                line = json.dumps(finding_json(finding, observation.observed_at, step))
            else:
                line = format_finding(finding, observation.observed_at, step)
            print(line, file=self.out)
        self.out.flush()


def observe(backend: Backend, reporter: Reporter) -> Observation:
    workspaces = backend.rift_workspaces()
    state = backend.window_server()
    if not state.displays:
        raise ProbeError("WindowServer reports no displays")
    if state.active_display_count != len(state.displays):
        reporter.note(
            f"warning: CGGetActiveDisplayList counts {state.active_display_count} displays,"
            f" NSScreen {len(state.displays)}; using the NSScreen ones"
        )
    findings = classify(workspaces, state.windows, state.displays)
    return Observation(state.observed_at, findings, workspaces, state)


def describe_workspace(workspace: RiftWorkspace) -> str:
    return f"{workspace.index} ({json.dumps(workspace.name)})"


def run_snapshot(backend: Backend, reporter: Reporter) -> int:
    observation = observe(backend, reporter)
    reporter.findings(observation, None)
    windows = sum(len(ws.windows) for ws in observation.workspaces)
    active = [describe_workspace(ws) for ws in observation.workspaces if ws.is_active]
    reporter.note(
        f"checked {windows} windows in {len(observation.workspaces)} workspaces"
        f" (active: {', '.join(active) or 'none'}) on {len(observation.window_server.displays)}"
        f" displays: {len(observation.findings)} finding(s)"
    )
    return EXIT_FINDINGS if observation.findings else EXIT_CLEAN


@dataclass(frozen=True)
class CycleConfig:
    workspaces: tuple[int, ...]
    rounds: int
    delay_ms: int
    settle_ms: int
    stop_on_finding: bool


def restore(
    backend: Backend, start: Sequence[RiftWorkspace], reporter: Reporter
) -> None:
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        try:
            current = backend.rift_workspaces()
        except ProbeError as err:
            reporter.note(
                f"cannot read Rift's state before restoring ({err}); switching back blindly"
            )
            current = ()
        for index in restore_switches(start, current):
            reporter.note(f"restore: switch to workspace {index}")
            try:
                backend.switch_workspace(index)
            except ProbeError as err:
                raise ProbeError(
                    f"could not switch back to workspace {index}: {err}"
                ) from err
    finally:
        signal.signal(signal.SIGINT, previous)


def run_cycle(backend: Backend, config: CycleConfig, reporter: Reporter) -> int:
    start = backend.rift_workspaces()
    unknown = unknown_workspaces(config.workspaces, start)
    if unknown:
        known = ", ".join(describe_workspace(ws) for ws in start)
        raise ProbeError(f"Rift has no workspace with index {unknown}; known: {known}")
    starting = [describe_workspace(ws) for ws in start if ws.is_active]
    focused = [describe_workspace(ws) for ws in start if ws.is_focused]
    reporter.note(
        f"starting: active {', '.join(starting)}; focused {', '.join(focused) or 'none'}"
    )

    found = 0
    try:
        for position, step in enumerate(cycle_steps(config.workspaces, config.rounds)):
            if position > 0:
                backend.sleep_ms(config.delay_ms)
            reporter.note(
                f"round {step.round}: switch to workspace {step.workspace_index}"
            )
            backend.switch_workspace(step.workspace_index)
            backend.sleep_ms(config.settle_ms)
            observation = observe(backend, reporter)
            reporter.findings(observation, step)
            found += len(observation.findings)
            if observation.findings and config.stop_on_finding:
                reporter.note("stopping at the first finding")
                break
    finally:
        restore(backend, start, reporter)
    reporter.note(f"cycle done: {found} finding(s)")
    return EXIT_FINDINGS if found else EXIT_CLEAN


def _non_negative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from err
    if value < 0:
        raise argparse.ArgumentTypeError(
            f"expected a non-negative integer, got {value}"
        )
    return value


def _positive_int(text: str) -> int:
    value = _non_negative_int(text)
    if value == 0:
        raise argparse.ArgumentTypeError("expected a positive integer, got 0")
    return value


def parse_index_list(text: str) -> tuple[int, ...]:
    items = [item.strip() for item in text.split(",") if item.strip()]
    if not items:
        raise argparse.ArgumentTypeError(
            "expected a comma-separated list of workspace indexes"
        )
    return tuple(_non_negative_int(item) for item in items)


@dataclass(frozen=True)
class SnapshotArgs:
    as_json: bool


@dataclass(frozen=True)
class CycleArgs:
    as_json: bool
    config: CycleConfig


def parse_args(argv: Sequence[str] | None) -> SnapshotArgs | CycleArgs:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--json", action="store_true", help="write findings as JSON lines"
    )

    parser = argparse.ArgumentParser(
        description="Check that Rift's windows are where Rift says."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("snapshot", parents=[common], help="run both checks once")
    cycle = commands.add_parser(
        "cycle",
        parents=[common],
        help="switch through workspaces and check after each switch",
    )
    cycle.add_argument(
        "--workspaces",
        type=parse_index_list,
        required=True,
        help="comma-separated 0-based Rift workspace indexes (the `index` of rift-cli query workspaces)",
    )
    cycle.add_argument("--rounds", type=_positive_int, required=True)
    cycle.add_argument(
        "--delay-ms",
        type=_non_negative_int,
        required=True,
        help="pause between switches",
    )
    cycle.add_argument(
        "--settle-ms",
        type=_non_negative_int,
        default=DEFAULT_SETTLE_MS,
        help=f"wait after a switch before checking (default {DEFAULT_SETTLE_MS})",
    )
    cycle.add_argument("--stop-on-finding", action="store_true")

    args = parser.parse_args(argv)
    as_json: bool = args.json
    if args.command == "snapshot":
        return SnapshotArgs(as_json=as_json)
    return CycleArgs(
        as_json=as_json,
        config=CycleConfig(
            workspaces=args.workspaces,
            rounds=args.rounds,
            delay_ms=args.delay_ms,
            settle_ms=args.settle_ms,
            stop_on_finding=args.stop_on_finding,
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    command = parse_args(argv)
    reporter = Reporter(as_json=command.as_json, out=sys.stdout, err=sys.stderr)
    try:
        backend = LiveBackend(find_rift_cli(os.environ))
        match command:
            case SnapshotArgs():
                return run_snapshot(backend, reporter)
            case CycleArgs(config=config):
                return run_cycle(backend, config, reporter)
    except KeyboardInterrupt:
        reporter.note("interrupted")
        return EXIT_INTERRUPTED
    except ProbeError as err:
        reporter.note(f"error: {err}")
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
