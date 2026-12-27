from dataclasses import replace

import numpy as np
import pytest

from rl_engine.actions import ActionCodec
from rl_engine.adapters.contract import ActionFeedback, RequestStatus
from rl_engine.errors import ActionError, AdapterError


def test_mapping_and_masks_reuse_provisional_config(config):
    codec = ActionCodec.from_config(config)
    assert codec.count == 4 and not codec.confirmed
    assert [codec.request(index).target_green_phase for index in range(codec.count)] == [0, 3, 6, 9]
    assert codec.index_for_phase(6) == 2
    available = (0, 2)
    mask = codec.mask(available)
    np.testing.assert_array_equal(mask, [True, False, True, False])
    assert codec.actions_from_mask(mask) == available
    assert codec.actions_from_mask(codec.mask(())) == ()
    changed = replace(config, provisional_ai=replace(config.provisional_ai, action_mapping=(9, 6, 3, 0)))
    assert ActionCodec.from_config(changed).request(np.int64(0)).target_green_phase == 9


def test_invalid_unavailable_actions_and_nonboolean_masks(config):
    codec = ActionCodec.from_config(config)
    for index in (-1, 4, True, 1.0, "1"):
        with pytest.raises(ActionError):
            codec.request(index)
    for phase in (1, 2, True, 3.0):
        with pytest.raises(ActionError):
            codec.index_for_phase(phase)
    for available in ((), (0,)):
        with pytest.raises(ActionError, match="unavailable"):
            codec.require_available(2, available)
    for available in ((0, 0), (True,), (4,), [0]):
        with pytest.raises(ActionError):
            codec.validate_availability(available)
    for mask in (np.ones(4, dtype=np.int64), np.ones(3, dtype=np.bool_), np.ones((1, 4), dtype=np.bool_)):
        with pytest.raises(ActionError):
            codec.actions_from_mask(mask)


def test_requested_and_applied_phases_are_independent(config):
    codec = ActionCodec.from_config(config)
    requested = codec.request(2)
    codec.validate_feedback(ActionFeedback(requested, RequestStatus.DEFERRED, None, "synthetic wait"), requested)
    codec.validate_feedback(ActionFeedback(requested, RequestStatus.OVERRIDDEN, 3, "synthetic override"), requested)
    with pytest.raises(AdapterError, match="APPLIED"):
        codec.validate_feedback(ActionFeedback(requested, RequestStatus.APPLIED, 3, None), requested)
    with pytest.raises(AdapterError, match="unsupported"):
        codec.validate_feedback(ActionFeedback(requested, RequestStatus.OVERRIDDEN, 1, None), requested)
