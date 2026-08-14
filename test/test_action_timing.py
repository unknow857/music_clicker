from __future__ import annotations

import queue

import pytest

import action


def _track(action_type: int = 0) -> action.LaneTrack:
    lane = action.LANES[0]
    return action.LaneTrack(
        track_id=1,
        lane_name=str(lane["name"]),
        lane=lane,
        key_name=str(lane["key"]),
        cls_id=action_type,
        action_type=action_type,
        first_seen_ts=0.0,
        last_seen_ts=0.0,
    )


def _observation(head_y: float, action_type: int = 0, height: float = 20.0) -> action.NoteObservation:
    lane = action.LANES[0]
    top = head_y - height if action_type == 1 else head_y - height * 0.5
    bottom = head_y if action_type == 1 else head_y + height * 0.5
    return action.NoteObservation(
        lane_name=str(lane["name"]),
        lane=lane,
        key_name=str(lane["key"]),
        cls_id=action_type,
        action_type=action_type,
        conf=0.99,
        cx=(float(lane["x_min"]) + float(lane["x_max"])) * 0.5,
        cy=head_y,
        top=top,
        bottom=bottom,
        head_y=head_y,
        dist_to_line=float(action.JUDGE_LINE_Y) - head_y,
    )


def test_queue_put_latest_discards_all_stale_packets() -> None:
    packets: queue.Queue[str] = queue.Queue(maxsize=3)
    packets.put_nowait("old-1")
    packets.put_nowait("old-2")

    action._queue_put_latest(packets, "latest")

    assert packets.get_nowait() == "latest"
    assert packets.empty()


def test_observation_timestamp_drives_track_kinematics() -> None:
    track = _track()

    action._update_track_from_observation(
        track,
        _observation(float(action.JUDGE_LINE_Y) - 100.0),
        observation_ts=10.0,
    )
    action._update_track_from_observation(
        track,
        _observation(float(action.JUDGE_LINE_Y) - 70.0),
        observation_ts=10.02,
    )

    assert track.prev_seen_ts == pytest.approx(10.0)
    assert track.last_seen_ts == pytest.approx(10.02)
    expected_speed = (
        (1.0 - action.SPEED_EMA_ALPHA) * action.DEFAULT_NOTE_SPEED_PX_PER_SEC
        + action.SPEED_EMA_ALPHA * 1500.0
    )
    assert track.speed_ema == pytest.approx(expected_speed)


def test_eta_freeze_keeps_absolute_hit_timestamp() -> None:
    track = _track()
    first_ts = 20.0

    action._update_track_from_observation(
        track,
        _observation(float(action.JUDGE_LINE_Y) - 20.0),
        observation_ts=first_ts,
    )
    frozen_hit_ts = track.predicted_hit_ts
    first_eta = track.eta_sec

    action._update_track_from_observation(
        track,
        _observation(float(action.JUDGE_LINE_Y) - 10.0),
        observation_ts=first_ts + 0.005,
    )

    assert frozen_hit_ts is not None
    assert track.predicted_hit_ts == pytest.approx(frozen_hit_ts)
    assert track.eta_sec == pytest.approx(float(first_eta) - 0.005)


def test_fixed_action_lead_has_no_self_adaptation() -> None:
    track = _track()
    track.predicted_hit_ts = 30.0

    scheduled = action._schedule_press_time(track, action.ACTION_LEAD_SEC)

    assert scheduled == pytest.approx(30.0 - action.ACTION_LEAD_SEC)
    assert track.predicted_hit_ts == 30.0
    assert not hasattr(action, "L_TOTAL_ADAPT_ALPHA")


def test_future_press_becomes_due_without_another_observation() -> None:
    track = _track()
    track.scheduled_press_ts = 40.0

    assert not action._is_press_due(track, 40.0 - action.CHORD_MERGE_SEC - 1e-4)
    assert action._is_press_due(track, 40.0 - action.CHORD_MERGE_SEC)


def test_long_note_release_deadline_only_extends() -> None:
    track = _track(action_type=1)
    track.predicted_hit_ts = 50.0
    track.press_sent_ts = 49.97
    track.hold_active = True
    track.ln_height_px = 100.0

    first_deadline = action._refresh_hold_release_deadline(track)
    assert first_deadline is not None

    track.ln_height_px = 1000.0
    extended_deadline = action._refresh_hold_release_deadline(track)
    assert extended_deadline is not None
    assert extended_deadline > first_deadline

    track.ln_height_px = 10.0
    unchanged_deadline = action._refresh_hold_release_deadline(track)
    assert unchanged_deadline == pytest.approx(extended_deadline)
    assert track.hold_timeout_ts == pytest.approx(
        track.press_sent_ts + action.LONG_HOLD_TIMEOUT_SEC
    )


def test_hold_deadline_is_checked_from_scheduler_clock() -> None:
    track = _track(action_type=1)
    track.hold_active = True
    track.predicted_release_ts = 60.0

    assert action._hold_release_reason(
        track,
        59.999,
        allow_visual_release=False,
    ) is None
    assert action._hold_release_reason(
        track,
        60.0,
        allow_visual_release=False,
    ) == "predicted_release"
