from copy import deepcopy
from typing import Any, Dict, List, Optional
import numpy as np

from negmas import SAONegotiator


from data_type.episode import Episode
from data_type.step import Step

from abc import ABC, abstractmethod

# interface
class NegosiatorFunctionality(ABC):
    @abstractmethod
    def attach_trainer(self, dict_of_trainer):
        pass

    @abstractmethod
    def build_state(self, state):
        pass

    @abstractmethod
    def on_negotiation_start(self, state):
        pass

    @abstractmethod
    def on_negotiation_end(self, state):
        pass

    @abstractmethod
    def respond(self, state, source=None):
        pass

    @abstractmethod
    def propose(self, state):
        pass

    @abstractmethod
    def build_episode_payload(self, state):
        pass

    @abstractmethod
    def reset_episode(self):
        pass

    @abstractmethod
    def sample_action(self, obs):
        pass

    @abstractmethod
    def decode_action(self, action_id):
        pass

    @abstractmethod
    def _offer_to_action_idx(self, offer):
        pass

    @abstractmethod
    def _offer_utility(self, offer):
        pass

    @abstractmethod
    def _mask_logits(self, logits, allow_accept):
        pass

    # @abstractmethod
    # def save(self, path):
    #     pass

    # @abstractmethod
    # def load(self, path):
    #     pass




class BaseNegotiator(SAONegotiator, NegosiatorFunctionality):
    """
    Base class untuk semua negotiator.

    Menyimpan:
    - memory langkah per episode
    - snapshot episode terakhir
    - ringkasan episode
    """

    def __init__(self, name: str, ufun, domain_spec: Any, trainers=None, **kwargs):
        super().__init__(name=name, ufun=ufun, **kwargs)
        self.name = name
        self.domain_spec = domain_spec

        self.memory: List[Dict[str, Any]] = []
        self.trainers = trainers if trainers is not None else {}
        self.ufun = ufun
        self.current_state_data = None


    def _domain_attr(self, key: str, default=None):
        if isinstance(self.domain_spec, dict):
            return self.domain_spec.get(key, default)
        return getattr(self.domain_spec, key, default)

    def on_negotiation_start(self, state):
        """
        Reset buffer episode saat negotiation dimulai.
        """
        # print("NEGOSIASI MULAI")
        self.memory = []

    def record_step(
        self,
        state=None,
        action=None,
        utility=None,
        value=None,
        q_value=None,
        log_prob=None,
        next_state=None
    ):
        """
        Simpan satu transition agar bisa dijadikan dataset.
        """
        self.memory.append(Step(
            state=state,
            action=action,
            utility=utility,
            value=value,
            q_value=q_value,
            log_prob=log_prob,
            next_state=next_state
        ))



    def on_negotiation_end(self, state):
        """
        Default: simpan episode lalu kosongkan memory.
        """
        # print("NEGOSIASI SELESAI")
