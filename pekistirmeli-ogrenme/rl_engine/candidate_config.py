"""Strict opt-in research configuration, separate from reported simulation facts."""

from dataclasses import dataclass
from pathlib import Path
import tomllib

from .actions import ActionCodec
from .config import AIConfig
from .environment.schema import FeatureSpec, NormalizationSpec, ObservationSchema
from .errors import ConfigurationError
from .rewards import CandidateRewardConfig, RewardComponentConfig


@dataclass(frozen=True)
class ResearchCandidate:
    schema: ObservationSchema
    reward: CandidateRewardConfig

    def to_metadata(self) -> dict:
        return {"state": self.schema.to_metadata(), "actions": self.reward.actions.to_metadata(),
                "reward": self.reward.to_metadata(), "is_provisional": True}


def _array(value, name: str) -> tuple:
    if not isinstance(value, list):
        raise ConfigurationError(f"{name} must be a TOML array")
    return tuple(value)


def load_candidate_config(path: str | Path, config: AIConfig) -> ResearchCandidate:
    try:
        with Path(path).open("rb") as stream:
            data = tomllib.load(stream)
        if set(data) != {"state", "reward"}:
            raise ConfigurationError("Candidate TOML requires exactly state and reward tables")
        state = dict(data["state"])
        ordering = _array(state.pop("lane_ordering"), "lane_ordering")
        groups = state.pop("features")
        if not isinstance(groups, list) or not groups or not state.get("state_version"):
            raise ConfigurationError("Candidate state requires feature tables and an explicit state_version")
        features = []
        for group in groups:
            arguments = dict(group)
            per_lane = arguments.pop("per_lane")
            if type(per_lane) is not bool or (per_lane and "lane_id" in arguments):
                raise ConfigurationError("per_lane must be boolean and cannot override lane_id")
            normalization = arguments.pop("normalization")
            if not isinstance(normalization, dict):
                raise ConfigurationError("Every candidate feature requires an explicit normalization table")
            arguments["normalization"] = NormalizationSpec(**normalization)
            if "categories" in arguments:
                arguments["categories"] = _array(arguments["categories"], "categories")
            lanes = ordering if per_lane else (arguments.pop("lane_id", None),)
            features.extend(FeatureSpec(lane_id=lane, **arguments) for lane in lanes)
        schema = ObservationSchema(lane_ordering=ordering, features=tuple(features), require_units=True, **state)
        actions = ActionCodec.from_config(config)
        for feature in features:
            if feature.encoding == "one_hot" and not set(feature.categories).issubset(actions.permitted_target_phases):
                raise ConfigurationError("State one-hot categories must be permitted target green phases")
        if not schema.is_synthetic and ordering != config.unresolved_integration.lane_ordering:
            raise ConfigurationError("Production lane ordering requires team-confirmed integration configuration")
        reward = dict(data["reward"])
        components = {name: RewardComponentConfig(**reward.pop(name)) for name in ("waiting", "queue", "throughput", "switching")}
        reward_config = CandidateRewardConfig(lane_ordering=ordering, actions=actions, **components, **reward)
        if reward_config.measurement_schema_version != schema.version or reward_config.is_synthetic != schema.is_synthetic:
            raise ConfigurationError("Candidate state/reward measurement versions and synthetic labels must agree")
        if reward_config.queue.enabled and reward_config.queue.unit != schema.queue_unit:
            raise ConfigurationError("Candidate queue reward and observation units must agree")
        return ResearchCandidate(schema, reward_config)
    except (OSError, tomllib.TOMLDecodeError, TypeError, KeyError, ValueError) as exc:
        if isinstance(exc, ConfigurationError):
            raise
        raise ConfigurationError(f"Cannot load research candidate {path}: {exc}") from exc
