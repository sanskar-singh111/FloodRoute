"""Date windows and Sentinel-1 pass/track selection, in plain Python.

This mirrors section 3 of reference/golaghat_road_check_v4.js. Earth Engine only
supplies the image list (id, time, pass, track); every choice is made here so it
can be unit tested without Earth Engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone

DAY_MS = 86_400_000


class SelectionError(Exception):
    """No usable Sentinel-1 images for the requested windows."""


# ---------------------------------------------------------------- dates

@dataclass(frozen=True)
class Window:
    """A date window. Like Earth Engine's filterDate, `end` is EXCLUDED."""

    start: date
    end: date

    @property
    def start_str(self) -> str:
        return self.start.isoformat()

    @property
    def end_str(self) -> str:
        return self.end.isoformat()


def parse_date(text: str) -> date:
    """Parse a strict YYYY-MM-DD date."""
    try:
        parsed = datetime.strptime(text, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        raise ValueError(f"'{text}' is not a valid date; use YYYY-MM-DD, e.g. 2026-08-10") from None
    if parsed.isoformat() != text:  # strptime accepts 2026-8-1; we do not
        raise ValueError(f"'{text}' is not a valid date; use YYYY-MM-DD, e.g. 2026-08-10")
    return parsed


def parse_window(start_text: str, end_text: str, name: str) -> Window:
    start, end = parse_date(start_text), parse_date(end_text)
    if end <= start:
        raise ValueError(
            f"--{name} {start_text} {end_text}: the end date is excluded, so it must be at "
            f"least one day after the start (for {start_text} alone use --{name} {start_text} "
            f"{date.fromordinal(start.toordinal() + 1).isoformat()})"
        )
    return Window(start, end)


def ms_to_date(ms: int) -> str:
    """Milliseconds since epoch -> 'YYYY-MM-DD' in UTC (as ee.Date.format does)."""
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


# ---------------------------------------------------------------- scenes

@dataclass(frozen=True)
class Scene:
    image_id: str
    time_ms: int
    orbit_pass: str
    track: int


@dataclass(frozen=True)
class Selection:
    orbit_pass: str
    track: int
    after_scenes: tuple[Scene, ...]
    before_scenes: tuple[Scene, ...]
    before_from_ms: int  # latest before time - 1 day (inclusive)
    before_to_ms: int  # latest before time + 1 day (exclusive)

    @property
    def after_dates(self) -> list[str]:
        return distinct_dates(self.after_scenes)

    @property
    def before_dates(self) -> list[str]:
        return distinct_dates(self.before_scenes)


def parse_rows(rows: list[list]) -> list[Scene]:
    """Turn reduceColumns(toList(4)) rows [index, time, pass, track] into Scenes."""
    return [Scene(str(r[0]), int(r[1]), str(r[2]), int(r[3])) for r in rows]


def distinct_dates(scenes) -> list[str]:
    return sorted({ms_to_date(s.time_ms) for s in scenes})


def choose_pass(before: list[Scene], after: list[Scene]) -> str:
    """DESCENDING if both windows have descending images, otherwise ASCENDING."""
    desc_before = any(s.orbit_pass == "DESCENDING" for s in before)
    desc_after = any(s.orbit_pass == "DESCENDING" for s in after)
    return "DESCENDING" if desc_before and desc_after else "ASCENDING"


def select_scenes(before: list[Scene], after: list[Scene]) -> Selection:
    """Pick pass, track and the images to mosaic, exactly as section 3 of v4.

    - Track: relativeOrbitNumber_start of the earliest after image on the chosen pass.
    - After images: images on the chosen pass AND that track in the after window.
      (The v4 script mosaicked every after image on the pass; images from another
      track have a different viewing geometry, so they are no longer mixed in.)
    - Before images: same pass and track, only those within one day of the latest one.
    """
    orbit_pass = choose_pass(before, after)

    after_pass = sorted((s for s in after if s.orbit_pass == orbit_pass), key=lambda s: s.time_ms)
    if not after_pass:
        raise SelectionError(
            f"No {orbit_pass} Sentinel-1 images in the after window "
            f"(found {len(after)} image(s) on any pass). Try a wider --after window."
        )
    track = after_pass[0].track
    after_track = [s for s in after_pass if s.track == track]

    before_same = [s for s in before if s.orbit_pass == orbit_pass and s.track == track]
    if not before_same:
        raise SelectionError(
            f"No {orbit_pass} before images on track {track} "
            f"(found {len(before)} before image(s) on any pass/track). "
            "Try a wider or earlier --before window."
        )
    latest = max(s.time_ms for s in before_same)
    lo, hi = latest - DAY_MS, latest + DAY_MS
    before_sel = sorted((s for s in before_same if lo <= s.time_ms < hi), key=lambda s: s.time_ms)

    return Selection(
        orbit_pass=orbit_pass,
        track=track,
        after_scenes=tuple(after_track),
        before_scenes=tuple(before_sel),
        before_from_ms=lo,
        before_to_ms=hi,
    )
