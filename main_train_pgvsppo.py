import argparse
import json
import os
import random
from types import SimpleNamespace

import numpy as np
import torch
import yaml
import sys

from agents.rl_agent import RLNegotiator
from agents.rule_agent import RuleBasedAgent
from environments.domain_builder import build_domain
from environments.negmas_env import NegMASBilateralEnv
from evaluation.metrics import compute_episode_metrics
from models.policy_network import PolicyNetwork
from models.value_network import ValueNetwork
from training.buffer import TrajectoryBuffer
from reward_shaper.reward_shaper import RewardConfig, RewardShaper
from trainers.ppo_trainer import PPOTrainer
from utils.io import ensure_dir, save_json, save_yaml, timestamp
from utils.logger import SimpleLogger
from utils.plotting import plot_training_history
from utils.utility import compute_utility
from training.loss_fns import *
from dataclasses import asdict, is_dataclass
from trainers.policy_gradient_trainer import PolicyGradientTrainer

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
    

def save_episode_json(path: str, episode):
    ensure_dir(os.path.dirname(path))

    # convert dataclass -> dict
    if is_dataclass(episode):
        episode = asdict(episode)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(episode, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--offline_dataset", type=str, default=None)
    parser.add_argument("--offline_algo", type=str, default=None, choices=["bc", "pg", "ppo", "mixed"])
    parser.add_argument("--save_prefix", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)

    set_seed(cfg["project"]["seed"])

    run_id = timestamp()
    prefix = args.save_prefix or run_id

    prefix = prefix + "_ActorCritic"

    trajectories_dir = os.path.join(cfg["paths"]["trajectories_dir"], prefix)
    models_dir = os.path.join(cfg["paths"]["models_dir"], prefix)
    runs_dir = os.path.join(cfg["paths"]["runs_dir"], prefix)

    ensure_dir(trajectories_dir)
    ensure_dir(models_dir)
    ensure_dir(runs_dir)

    save_yaml(os.path.join(runs_dir, "resolved_config.yaml"), cfg)

    logger = SimpleLogger(prefix=f"TRAIN-{prefix}")
    logger.log("Loading domain...")

    domain_spec, learner_ufun, opponent_ufun = build_domain(
        cfg["env"]["domain_path"],
        max_combinations=cfg["env"]["max_action_library"],
    )

    logger.log(f"Domain loaded: {domain_spec.domain_name}")
    logger.log(f"Issue count: {len(domain_spec.issues)}")
    logger.log(f"Action library size: {len(domain_spec.action_library)}")

    # print(f"Domain: \n\n")

    i = 0
    for key, value in domain_spec.__dict__.items():
        # print(f"{key}: {value}\n")
        i +=1

    # print(f"agreeement: {domain_spec.__dict__["action_library"][12]}")

    # print(f"{i}")

    # print(f"learner_ufun: {learner_ufun}")
    # print(f"opponent_ufun: {opponent_ufun}")



    reward_cfg_user = RewardConfig(
        reward_mode=cfg["training"]["reward_mode"],
        terminal_bonus=cfg["training"]["terminal_bonus"],
        no_deal_penalty=cfg["training"]["no_deal_penalty"],
        time_penalty=cfg["training"]["time_penalty"],
        utility_scale=cfg["training"]["utility_scale"],
    )
    reward_shaper_user = RewardShaper(
        reward_cfg_user,
        utility_min=domain_spec.utility_min,
        utility_max=domain_spec.utility_max,
    )

    state_dim_user = 3
    action_dim_user = len(domain_spec.action_library) + 1

    policy_net_user = PolicyNetwork(state_dim_user, action_dim_user).to(args.device)
    value_net_user = ValueNetwork(state_dim_user).to(args.device)
    policy_optimizer_user = torch.optim.Adam(policy_net_user.parameters(), lr=cfg["training"]["lr"])
    value_optimizer_user = torch.optim.Adam(value_net_user.parameters(), lr=cfg["training"]["lr"])

    trainer_user = PPOTrainer(gamma=cfg["training"]["time_penalty"], gae_lambda=0.95, clip_ratio=0.2, value_coef=0.5, entropy_coef=0.01, gradient_clip_norm=0.5, device="cpu", epoch=10, reward_shaper=reward_shaper_user, batch_size=32)
    trainer_user.attach_models({
        "policy": {
            "model": policy_net_user,
            "optimizer": policy_optimizer_user,
            "config": {
                "state_dim": state_dim_user,
                "hidden_dim": 128,
                "action_dim": action_dim_user,
            }
        },
        "value": {
            "model": value_net_user,
            "optimizer": value_optimizer_user,
            "config": {
                "state_dim": state_dim_user,
                "hidden_dim": 128,
            }
        }
    })





    reward_cfg_opponent = RewardConfig(
        reward_mode=cfg["training"]["reward_mode"],
        terminal_bonus=cfg["training"]["terminal_bonus"],
        no_deal_penalty=cfg["training"]["no_deal_penalty"],
        time_penalty=cfg["training"]["time_penalty"],
        utility_scale=cfg["training"]["utility_scale"],
    )
    reward_shaper_opponent = RewardShaper(
        reward_cfg_opponent,
        utility_min=domain_spec.utility_min,
        utility_max=domain_spec.utility_max,
    )
    state_dim_opponent = 3
    action_dim_opponent = len(domain_spec.action_library) + 1
    policy_net_opponent = PolicyNetwork(state_dim_opponent, action_dim_opponent).to(args.device)
    policy_optimizer_opponent = torch.optim.Adam(policy_net_opponent.parameters(), lr=cfg["training"]["lr"])

    trainer_opponent = PolicyGradientTrainer(gamma=cfg["training"]["time_penalty"], epoch=1, device="cpu", batch_size=32, reward_shaper=reward_shaper_opponent)
    trainer_opponent.attach_models(
        {
            "policy":{
                "model": policy_net_opponent,
                "optimizer": policy_optimizer_opponent,
                "config": {
                    "state_dim": state_dim_opponent,
                    "hidden_dim": 128,
                    "action_dim": action_dim_opponent
                }
            } 
        }
    )


    history = {
        "loss": [],
        "policy_loss": [],
        "value_loss": [],
        "entropy": [],
        "deal_rate": [],
        "u_learner": [],
        "u_opponent": [],
        "social_welfare": [],
        "utility_gap": [],
        "nash_product": [],
        "concession_learner": [],
        "concession_opponent": [],
        "episode_length": [],
    }

    trajectory_buffer = TrajectoryBuffer()

    logger.log("Starting training...")

    for episode in range(1, cfg["training"]["episodes"] + 1):
        user_agent = RLNegotiator(
            name="learner_rl",
            ufun=learner_ufun,
            domain_spec=domain_spec,
            state_dim=state_dim_user,
        )

        user_agent.attach_trainer({
            "main_trainer": trainer_user})
        
        trainer_user.attach_agent(user_agent)
        
        opponent_agent =RLNegotiator(
            name="learner_rl",
            ufun=learner_ufun,
            domain_spec=domain_spec,
            state_dim=state_dim_opponent,
        )

        opponent_agent.attach_trainer(
            {"main_trainer": trainer_opponent}
        )

        trainer_opponent.attach_agent(opponent_agent)

        env = NegMASBilateralEnv(domain_spec=domain_spec, max_steps=cfg["training"]["max_steps"])
        agreement, _ = env.run(user_agent, opponent_agent)

        print(f"Episode {episode} - Agreement: {agreement}")

        episode_payload = user_agent.build_episode_payload(
            agreement=agreement
        )
        # print("USER AGENT:\n")
        # print(f"Episode payload built: {episode_payload}")

        # print(f"\n\n")

        # for step in episode_payload.steps:
        #     for key, value in step.__dict__.items():
        #         print(f"{key}: {value}")

        # print(f"\n\nOPPONENT AGENT:\n")
        # episode_payload_opponent = opponent_agent.build_episode_payload(agreement=agreement)

        # print(f"Episode payload built: {episode_payload_opponent}")

        # print(f"\n\n")

        # for step in episode_payload_opponent.steps:
        #     for key, value in step.__dict__.items():
        #         print(f"{key}: {value}")
        


        # Metric per episode
        metrics = compute_episode_metrics(
            agreement=agreement,
            domain_spec=domain_spec,
            max_steps=cfg["training"]["max_steps"],
            learner_ufun=learner_ufun,
            opponent_ufun=opponent_ufun,
            user_agent=user_agent,
            opponent_agent=opponent_agent,
        )


        # add meta info to payload
        if episode_payload.meta is None:
            episode_payload.meta = {}

        episode_payload.meta.update(metrics)
        episode_payload.meta["episode"] = episode + 1
        episode_payload.meta["domain_name"] = domain_spec.domain_name
        episode_payload.meta["mode"] = cfg["training"]["mode"]

        # add to trajectory buffer
        trajectory_buffer.add_episode(episode_payload)


        # Simpan per-episode JSON
        ep_path = os.path.join(trajectories_dir, f"episode_{episode+1:04d}.json")
        save_episode_json(ep_path, episode_payload)


        # update
        if (episode) % cfg["training"]["update_every"] == 0:
            update_info = trainer_user.update()
            update_info_opponent = trainer_opponent.update()
        else:
            update_info = {}
        if update_info:
            if "loss" in update_info:
                history["loss"].append(update_info["loss"])
            if "policy_loss" in update_info:
                history["policy_loss"].append(update_info["policy_loss"])
            if "value_loss" in update_info:
                history["value_loss"].append(update_info["value_loss"])
            if "entropy" in update_info:
                history["entropy"].append(update_info["entropy"])

        history["deal_rate"].append(metrics["deal"])
        history["u_learner"].append(metrics["u_learner"])
        history["u_opponent"].append(metrics["u_opponent"])
        history["social_welfare"].append(metrics["social_welfare"])
        history["utility_gap"].append(metrics["utility_gap"])
        history["nash_product"].append(metrics["nash_product"])
        history["concession_learner"].append(metrics["concession_learner"])
        history["concession_opponent"].append(metrics["concession_opponent"])
        history["episode_length"].append(metrics["episode_length"])



        # eval and checkpointing
        if (episode) % cfg["training"]["eval_every"] == 0:
            ckpt_path = os.path.join(models_dir, f"checkpoint_ep{episode}.pt")
            trainer_user.save_checkpoint(
                ckpt_path,
                extra={
                    "episode": episode,
                    "domain_name": domain_spec.domain_name,
                    "mode": cfg["training"]["mode"],
                    "state_dim": state_dim_user,
                    "action_dim": action_dim_user,
                },
            )
            logger.log(f"Checkpoint saved: {ckpt_path}")

        user_agent.reset_episode()
        trainer_user.reset_episodes()
        trainer_opponent.reset_episodes()
    # Final checkpoint
    final_ckpt = os.path.join(models_dir, "final_checkpoint.pt")
    trainer_user.save_checkpoint(
        final_ckpt,
        extra={
            "episode": cfg["training"]["episodes"],
            "domain_name": domain_spec.domain_name,
            "mode": cfg["training"]["mode"],
            "state_dim": state_dim_user,
            "action_dim": action_dim_user,
        },
    )

    # Simpan dataset JSONL
    dataset_path = os.path.join(trajectories_dir, "dataset.jsonl")
    trajectory_buffer.save_jsonl(dataset_path)

    save_json(os.path.join(runs_dir, "training_history.json"), history)

    if cfg["evaluation"]["save_plots"]:
        plot_training_history(history, save_dir=runs_dir)
        for key, value in history.items():
            print(f"{key}: {value}\n\n")
        print(f"panjang episode: {len(history['deal_rate'])}")

    logger.log(f"Training finished. Final checkpoint: {final_ckpt}")
    logger.log(f"Trajectory dataset saved: {dataset_path}")

        

if __name__ == "__main__":
    main()  

