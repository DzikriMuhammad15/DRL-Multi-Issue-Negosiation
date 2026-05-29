from copy import deepcopy

import numpy as np
import torch

from negmas import ResponseType

from agents.base_agent import BaseNegotiator
from models.policy_network import PolicyNetwork
from models.value_network import ValueNetwork
from utils.utility import compute_utility
from utils.utility import object_to_dict

from data_type.step import Step
from data_type.episode import Episode

class RLNegotiator(BaseNegotiator):
    """
    RL Negotiator:
    - Online + Offline learning ready
    - Menyimpan full trajectory
    - Compatible dengan PPO / PG trainer
    """

    def __init__(
        self,
        name: str,
        ufun,
        domain_spec,
        state_dim: int = 3,
        trainers=None,
        **kwargs,
    ):
        super().__init__(name=name, ufun=ufun, domain_spec=domain_spec, trainers=trainers, **kwargs)

        self.action_library = self._domain_attr("action_library")
        self.action_dim = len(self.action_library) + 1  # 0 = ACCEPT

        self.utility_min = self._domain_attr("utility_min")
        self.utility_max = self._domain_attr("utility_max")

        self.issue_names = self._domain_attr("issue_names")
        self.best_outcome = self._domain_attr("best_outcome")
        self.worst_outcome = self._domain_attr("worst_outcome")

        self.state_dim = state_dim
        self.device = "cpu" if not torch.cuda.is_available() else "cuda"

    def attach_trainer(self, dict_of_trainer):
        """
        harus: agent.attach_trainer({
            "main_trainer (harus "main_trainer")": PPOTrainer(...),
        })
        """
        for key, trainer in dict_of_trainer.items():
            self.trainers[key] = trainer

    def build_state(self, state, offer=None):
        """
        State:
        [current_util, time, has_offer]
        """
        if offer is None:
            offer = self.best_outcome

        current_u = self._offer_utility(offer)

        current_norm = self._normalize_utility(current_u)

        relative_time = float(getattr(state, "relative_time", 0.0))
        has_offer = 1.0 if offer is not None else 0.0

        return np.array([current_norm, relative_time, has_offer], dtype=np.float32)
    

    def build_episode_payload(self, agreement):
        """
        Format episode untuk dataset statis.
        """
        steps = deepcopy(self.memory)
        states, actions, log_probs, values, utilities, next_states = [], [], [], [], [], []

        for step in steps:
            states.append(step.state)
            actions.append(int(step.action))
            log_probs.append(0.0 if step.log_prob is None else float(step.log_prob))
            values.append(0.0 if step.value is None else float(step.value))
            utilities.append(0.0 if step.utility is None else float(step.utility))
            next_states.append(step.next_state)

        meta = {
            "agent_name": self.name,
            "utility_min": float(self.utility_min),
            "utility_max": float(self.utility_max),
            "n_steps": len(steps),
            "has_agreement": agreement is not None,
        }

        return Episode(
            agent_name=self.name,
            terminal_utility=self._offer_utility(agreement) if agreement is not None else -1.0,
            agreement=agreement,
            states=states,
            actions=actions,
            values=values,
            log_probs=log_probs,
            utilities=utilities,
            q_values=None,
            steps=steps,
        )




    def on_negotiation_end(self, state):
        if self.current_state_data:
            next_state = object_to_dict(state)
            self.record_step(
                state=self.current_state_data["state"],
                action=self.current_state_data["action"],
                utility=self.current_state_data["utility"],
                value=self.current_state_data["value"],
                log_prob=self.current_state_data["log_prob"],
                next_state=next_state,
            )
            self.current_state_data = None

            
        agreement = getattr(state, "agreement", None)
        reward = compute_utility(self.ufun, agreement, self.issue_names) if agreement is not None else -1.0

        # print(f"isi self.trainer = {self.trainers}")
        if len(self.trainers) > 0:
            payload = self.build_episode_payload(agreement)
            for trainer_name, trainer in self.trainers.items():
                # print(f"Storing episode in trainer: {trainer_name}")
                trainer.store_episode(payload)
        # print("FINAL MEMORY LENGTH:", len(self.memory))


    def _mask_logits(self, logits, allow_accept: bool):
        if allow_accept:
            return logits
        masked = logits.clone()
        masked[..., 0] = -1e9
        return masked
    
    def sample_action(self, obs, allow_accept=True):
        x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

        main_trainer = self.trainers.get("main_trainer")

        if(main_trainer is None):
            raise ValueError("No main_trainer attached to the agent."
                             "Please attach a trainer using agent.attach_trainer({'main_trainer': your_trainer})")

        policy = main_trainer.models.get("policy").get("model")
        is_using_value_net = main_trainer.models.get("value")
        if(is_using_value_net):
            value_net = main_trainer.models.get("value").get("model")

        value = None
        with torch.no_grad():
            logits = policy(x)
            logits = self._mask_logits(logits, allow_accept)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            if(is_using_value_net):
                value = value_net(x)
            # print(f"logits: {logits}, action: {action}")
        return int(action.item()), float(log_prob.item()), float(value.item()) if value is not None else None

    def decode_action(self, action_id: int):
        if action_id <= 0:
            return None
        idx = min(action_id - 1, len(self.action_library) - 1)
        return self.action_library[idx]
    
    def _offer_to_action_idx(self, offer):
        if offer is None:
            return 0  # ACCEPT
        try:
            idx = self.action_library.index(offer)
            return idx + 1  # +1 karena 0 = ACCEPT
        except ValueError:
            return 0  # Jika offer tidak dikenali, anggap sebagai ACCEPT
        
    def _normalize_utility(self, u: float) -> float:
        # print(f"utility_min: {self.utility_min}, utility_max: {self.utility_max}, u: {u}")
        denom = max(1e-8, self.utility_max - self.utility_min)
        return (float(u) - self.utility_min) / denom

    def _offer_utility(self, offer):
        return compute_utility(self.ufun, offer, self.issue_names)
    
    def respond(self, state, source=None):
        # print("Responding (user)...")
        offer = state.current_offer


        if self.current_state_data:
            next_state = object_to_dict(state)
            self.record_step(
                state=self.current_state_data["state"],
                action=self.current_state_data["action"],
                utility=self.current_state_data["utility"],
                value=self.current_state_data["value"],
                log_prob=self.current_state_data["log_prob"],
                next_state=next_state,
            )
            self.current_state_data = None


        if offer is None:
            # print("No offer to respond to (user).")
            return ResponseType.REJECT_OFFER

        obs = self.build_state(state, offer)
        action_id, log_prob, value = self.sample_action(obs, allow_accept=True)

        current_u = self._offer_utility(offer)

        if action_id == 0:
            # print(f"accepting offer: {offer}. user")
            self.current_state_data = {
                "state": object_to_dict(state),
                "action": action_id,
                "utility": current_u,
                "value": value,
                "log_prob": log_prob,
            }
            return ResponseType.ACCEPT_OFFER
        # print(f"rejecting offer: {offer}. user")
        return ResponseType.REJECT_OFFER

    def propose(self, state, dest=None):
        # print("Proposing (user)...")
        offer_opponent = state.current_offer
        obs = self.build_state(state, offer_opponent)
        action_id, log_prob, value = self.sample_action(obs, allow_accept=False)

        offer = self.decode_action(action_id)

        current_u = self._offer_utility(offer)

        # print(f"proposing offer: {offer}. user")
        # print(f"proposed offer utility: {current_u}")

        self.current_state_data = {
            "state": object_to_dict(state),
            "action": action_id,
            "utility": current_u,
            "value": value,
            "log_prob": log_prob,
        }
        return offer
    
    def reset_episode(self):
        self.memory = []
        self.current_state_data = None

  

