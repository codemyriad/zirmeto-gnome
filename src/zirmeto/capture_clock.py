# SPDX-License-Identifier: GPL-3.0-or-later
"""Sparse native sample/host-clock observations for the S-12 elapsed-time map.

Keep the first sample stamp, one point per ten source seconds and the latest buffer's
first-sample stamp. Arrival time and inferred buffer ends are never observations.
Invalid/backwards observations are ignored; saved PCM is never changed here.

Audio can be read while recording only up to the last kept point, so their
distance is how long live words wait. Readers accept any distance. After eight
hours a point per minute keeps session.json and the 512 KiB worker request small.

The map drops a point more than 1 % off the line from the last one it used, so a
lost 210 ms needs 21 s of line. When a file ends sooner, points before the loss
are removed: otherwise everything after it would stay early by the whole loss.
"""

SPACING_S = 10
LONG_SPACING_S = 60
LONG_AFTER_NS = 8 * 3600 * 1_000_000_000
# A loss of 1 s or more is written as silence; a shorter one needs at most 100 s of line.
# This leaves room for a second one.
END_LINE_S = 200
# Not worth a changed map: the 1 % rule leaves such an error only on the last 5 s.
END_ERROR_S = 0.05


class ClockAnchors:
    def __init__(self, rate, origin_ns):
        if type(rate) is not int or not 8000 <= rate <= 192000 or type(origin_ns) is not int or origin_ns < 0:
            raise ValueError("Invalid native clock geometry")
        self.rate = rate
        self.origin_ns = origin_ns
        self.fixed = []
        self.latest = None

    def add(self, sample_index, host_ns):
        if type(sample_index) is not int or type(host_ns) is not int or sample_index < 0:
            return
        relative = host_ns - self.origin_ns
        if not 0 <= relative <= 2**63:
            return
        point = sample_index, relative
        if self.latest is not None and (point[0] <= self.latest[0] or point[1] <= self.latest[1]):
            return
        # Session time, not a point count: a rotated file starts a new list.
        spacing = SPACING_S if relative < LONG_AFTER_NS else LONG_SPACING_S
        if not self.fixed or sample_index - self.fixed[-1][0] >= self.rate * spacing:
            self.fixed.append(point)
        self.latest = point

    def _fixed_at_end(self):
        """The fixed points without the last few, if only that lets the map reach the latest stamp."""
        from .library_v2.mixdown import valid_anchors

        last, at = self.latest
        used = valid_anchors([*self.fixed, self.latest], self.rate)
        index, seconds = used[-1]
        if abs(at / 1e9 - seconds - (last - index) / self.rate) <= END_ERROR_S:
            return self.fixed
        # Removing a point changes nothing before it, so only the end of the list is checked again.
        first = next((i for i, _ in reversed(used) if last - i > self.rate * END_LINE_S), used[0][0])
        line = [point for point in self.fixed if point[0] >= first]
        while index != last:
            if index == first:
                return self.fixed
            # A point rejected before can be used now, and must then go as well.
            line = [point for point in line if point[0] != index]
            index = valid_anchors([*line, self.latest], self.rate)[-1][0]
        return [point for point in self.fixed if point[0] < first] + line

    def values(self, *, ended=False):
        """The points to save. `ended`: no audio follows in this file, so the latest stamp is its end."""
        values = list(self._fixed_at_end() if ended and self.latest is not None else self.fixed)
        if self.latest is not None and self.latest != self.fixed[-1]:
            values.append(self.latest)
        return [list(point) for point in values]


def mapped_end_sample(frames, rate, offset_ms, anchors, *, decoded_frames=None):
    """Cheap scalar projection of Mapping.end, without importing NumPy in GTK.

    Use the core's exact knot validation and 48 kHz grid. Playback/recognition
    sample positions still use Mapping itself on their worker threads.
    """
    from .library_v2.mixdown import valid_anchors
    from .placement import frame

    points = valid_anchors(anchors, rate)
    length = round(frames * 48000 / rate) if decoded_frames is None else decoded_frames
    origin = frame(offset_ms or 0, 48000)
    if len(points) < 2:
        return length + origin
    xs = [index * 48000 / rate for index, _ in points]
    seconds = [at for _, at in points]

    def linear(x, ys):
        from bisect import bisect_right

        right = min(max(1, bisect_right(xs, x)), len(xs) - 1)
        left = right - 1
        slope = (ys[right] - ys[left]) / (xs[right] - xs[left])
        return ys[left] + (x - xs[left]) * slope

    zero = linear(0, seconds)
    timeline = [origin + (at - zero) * 48000 for at in seconds]
    return round(linear(length, timeline))
