from follow.safety import HEARTBEAT_S, LOST_DISARM_S, Safety

GO = (2, 20, 5)


def test_starts_disarmed_and_sends_zeros():
    s = Safety()
    assert not s.armed and s.gate(GO, t=0.0, seen=True) == (0, 0, 0)


def test_arming_needs_a_target_and_the_marker_in_view():
    s = Safety()
    assert not s.arm(t=0.0, has_target=False, seen=True)
    assert not s.arm(t=0.0, has_target=True, seen=False)
    assert s.arm(t=0.0, has_target=True, seen=True) and s.armed


def test_armed_with_a_live_control_page_passes_commands():
    s = Safety()
    s.heartbeat(0.0)
    s.arm(0.0, True, True)
    assert s.gate(GO, t=0.5, seen=True) == GO


def test_control_page_goes_quiet_disarms():
    s = Safety()
    s.heartbeat(0.0)
    s.arm(0.0, True, True)
    assert s.gate(GO, t=HEARTBEAT_S + 0.1, seen=True) == (0, 0, 0)
    assert not s.armed and "control page" in s.reason


def test_marker_lost_too_long_disarms():
    s = Safety()
    s.arm(0.0, True, True)
    for t in (0.2, 0.5):
        s.heartbeat(t)
        s.gate(GO, t=t, seen=False)
    assert s.armed                                          # a short dropout doesn't disarm
    s.heartbeat(LOST_DISARM_S + 0.1)
    assert s.gate(GO, t=LOST_DISARM_S + 0.1, seen=False) == (0, 0, 0) and not s.armed


def test_stop_disarms_immediately():
    s = Safety()
    s.heartbeat(0.0)
    s.arm(0.0, True, True)
    s.stop("STOP pressed")
    assert s.gate(GO, t=0.1, seen=True) == (0, 0, 0) and s.reason == "STOP pressed"
