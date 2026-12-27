from rl_engine.adapters.contract import SimulationAdapter, RequestStatus


def test_deterministic_episode_requested_vs_applied_feedback(adapter):
    assert isinstance(adapter, SimulationAdapter)

    def episode():
        initial = adapter.reset()
        requested = adapter.request_action(2)
        deferred = adapter.advance()
        assert deferred.feedback.requested == requested
        assert deferred.feedback.status is RequestStatus.DEFERRED
        assert deferred.feedback.applied_target_green_phase is None
        assert deferred.terminated is False
        requested = adapter.request_target_phase(0)
        terminal = adapter.advance()
        assert terminal.feedback.requested == requested
        assert terminal.feedback.applied_target_green_phase == 3
        assert terminal.feedback.status is RequestStatus.OVERRIDDEN
        assert terminal.is_mock and terminal.terminated and not terminal.truncated
        assert terminal.termination_reason == "mock_script_exhausted"
        return initial, deferred, terminal

    assert episode() == episode()
    assert adapter.scenario == "low"
    assert adapter.seed == 101
