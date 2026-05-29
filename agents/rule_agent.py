from negmas import ResponseType

from agents.base_agent import BaseNegotiator
from utils.utility import compute_utility
from utils.utility import object_to_dict

from data_type.step import Step
from data_type.episode import Episode

from copy import deepcopy


class RuleBasedAgent(BaseNegotiator):
    def __init__(self, name, ufun, domain_spec, trainers=None, initial_threshold=0.6, concession_power=1.5, **kwargs):
        super().__init__(name=name, ufun=ufun, domain_spec=domain_spec, trainers=trainers, **kwargs)

        self.action_library = self._domain_attr("action_library")
        self.utility_min = float(self._domain_attr("utility_min"))
        self.utility_max = float(self._domain_attr("utility_max"))
        self.issue_names = self._domain_attr("issue_names")

        self.initial_threshold = initial_threshold
        self.concession_power = concession_power
        self.current_state_data = None

    def _normalize(self, u):
        return (u - self.utility_min) / max(1e-8, self.utility_max - self.utility_min)

    def _denormalize(self, unorm):
        return self.utility_min + unorm * (self.utility_max - self.utility_min)

    def _aspiration(self, t):
        t = min(max(float(t), 0.0), 1.0)
        return 1.0 - (t ** self.concession_power) * (1.0 - self.initial_threshold)

    def _closest_offer(self, target):
        best, best_gap = None, float("inf")
        for o in self.action_library:
            u = compute_utility(self.ufun, o, self.issue_names)
            gap = abs(u - target)
            if gap < best_gap:
                best_gap = gap
                best = o
        return best if best is not None else self.action_library[0]


    def attach_trainer(self, dict_of_trainer):
        pass

    def build_state(self, state, offer=None):
        pass

    def reset_episode(self):
        pass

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

    def _mask_logits(self, logits, allow_accept: bool):
        if allow_accept:
            return logits
        masked = logits.clone()
        masked[..., 0] = -1e9
        return masked
    
    def sample_action(self, obs, allow_accept: bool):
        pass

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


    def _offer_utility(self, offer):
        return compute_utility(self.ufun, offer, self.issue_names)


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


        if len(self.trainers) > 0:
            payload = self.build_episode_payload(agreement)
            for trainer in self.trainers:
                trainer.store_episode(payload)
        # print("FINAL MEMORY LENGTH:", len(self.memory))


    def respond(self, state, source=None):
        # print("Responding (opponent)...")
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


        offer = state.current_offer
        if offer is None:
            # print("No offer to respond to (opponent).")
            return ResponseType.REJECT_OFFER

        u = compute_utility(self.ufun, offer, self.issue_names)
        u_norm = self._normalize(u)
        target = self._aspiration(state.relative_time)

        current_u = self._offer_utility(offer)
        # print(f"u_norm (opponent): {u_norm}, target: {target}, offer: {offer}")
        if u_norm >= target:
            # print(f"accepting offer (opponent): {offer}")
            self.current_state_data = {
                "state": object_to_dict(state),
                "action": 0, # accept
                "utility": current_u,
                "value": None,
                "log_prob": None,
                "q_value": None,
            }
            return ResponseType.ACCEPT_OFFER
        # print(f"rejecting offer: {offer}. opponent")
        return ResponseType.REJECT_OFFER

    def propose(self, state, dest=None):
        # print("Proposing (opponent)...")
        target = self._aspiration(state.relative_time)
        target_u = self._denormalize(target)

        offer = self._closest_offer(target_u)
        utility = compute_utility(self.ufun, offer, self.issue_names)
        action_id = self._offer_to_action_idx(offer)
        # print(f"proposing offer: {offer}. opponent")
        self.current_state_data = {
            "state": object_to_dict(state),
            "action": action_id,
            "utility": utility,
            "value": None,
            "log_prob": None,
            "q_value": None,
        }
        return offer
