"""
Eco-Logistics v2 — Standalone GRPO training script.

Runs GRPO post-training against the v2 environment with:
- Curriculum learning: starts at level 0, advances on 80% success rate
- Receding-horizon replanning: agent emits plans every 4 steps
- Single-reward (grader-only) — proven to be the only configuration that
  doesn't collapse on this task (see writeup §4.4)

Usage:
    python train_v2_grpo.py --env-url https://lokeshrao226-eco-logistics.hf.space
    python train_v2_grpo.py --local           # use in-process EcoLogisticsEnv
    python train_v2_grpo.py --steps 30 --num-generations 4

The script is designed to be:
- Standalone (no Colab notebook required)
- Runnable from CLI for reproducibility
- Convertible to a notebook cell-by-cell for the v9 notebook later
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainConfig:
    # env
    env_url: str = "https://lokeshrao226-eco-logistics.hf.space"
    use_local_env: bool = False
    n_unique_prompts: int = 50
    train_seed_range: Tuple[int, int] = (0, 50)

    # GRPO
    max_steps: int = 30
    num_generations: int = 4
    per_device_batch: int = 1
    grad_accum_steps: int = 4
    learning_rate: float = 2e-6
    max_prompt_length: int = 1024
    max_completion_length: int = 1024

    # v2 features
    plan_horizon: int = 25                # full episode length for v2 tasks
    replan_interval: int = 4              # chunk size
    use_curriculum: bool = True           # auto-advance through levels
    use_multiagent: bool = False          # single-agent for first training run

    # reward
    grader_scale: float = 10000.0
    format_penalty_invalid: float = -1000.0

    # paths
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    sft_warmup_lora: Optional[str] = None  # path to optional SFT checkpoint
    output_dir: str = "./grpo-eco-logistics-v2"
    final_lora_dir: str = "./grpo-eco-logistics-v2-lora"

    # logging
    log_every: int = 5
    log_path: str = "./train_v2_log.jsonl"


# ─────────────────────────────────────────────────────────────────────────────
# HTTP CLIENT FOR v2 ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

class V2EnvClient:
    """Minimal HTTP client for v2 env endpoints. No auth, just session-id header."""

    def __init__(self, base_url: str, session_id: str = "train-v2"):
        self.base_url = base_url.rstrip("/")
        self.session_id = session_id
        try:
            import requests
            self._req = requests
        except ImportError:
            raise RuntimeError("requests package required. pip install requests")

    @property
    def headers(self) -> Dict[str, str]:
        return {"x-session-id": self.session_id, "Content-Type": "application/json"}

    def _post(self, path: str, payload: Optional[Dict] = None, timeout: float = 30.0):
        url = f"{self.base_url}{path}"
        for attempt in range(3):
            try:
                r = self._req.post(url, json=payload, headers=self.headers, timeout=timeout)
                r.raise_for_status()
                return r.json()
            except Exception as e:
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))

    def _get(self, path: str, timeout: float = 30.0):
        url = f"{self.base_url}{path}"
        for attempt in range(3):
            try:
                r = self._req.get(url, headers=self.headers, timeout=timeout)
                r.raise_for_status()
                return r.json()
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))

    # ─── Reset / curriculum ─────────────────────────────────────────────────
    def reset_v2(self, task_id: str, seed: int) -> Dict:
        return self._post("/reset_v2", {"task_id": task_id, "seed": seed, "use_v2": True})

    def reset_curriculum(self, seed: int) -> Dict:
        return self._post("/reset_curriculum", {"seed": seed})

    def curriculum_state(self) -> Dict:
        return self._get("/curriculum_state")

    def force_curriculum_level(self, level: int):
        return self._post(f"/force_curriculum_level?level={level}")

    # ─── Plan + chunk (single-agent) ────────────────────────────────────────
    def submit_plan(self, plan_dict: Dict):
        return self._post("/submit_plan", {"plan": plan_dict})

    def submit_revised_plan(self, plan_dict: Dict):
        return self._post("/submit_revised_plan", {"plan": plan_dict})

    def run_chunk(self, chunk_size: Optional[int] = None) -> Dict:
        path = "/run_chunk" if chunk_size is None else f"/run_chunk?chunk_size={chunk_size}"
        return self._post(path)

    # ─── Multi-agent ────────────────────────────────────────────────────────
    def submit_multiagent_plans(self, plans: Dict[str, Dict]):
        return self._post("/submit_multiagent_plans", {"plans": plans})

    def run_multiagent_chunk(self) -> Dict:
        return self._post("/run_multiagent_chunk")

    # ─── Grader ─────────────────────────────────────────────────────────────
    def grader(self, task_id: str) -> Dict:
        return self._post("/grader", {"task_id": task_id})


class LocalEnvClient:
    """Drop-in replacement that uses an in-process EcoLogisticsEnv instead of HTTP.
    Useful for fast iteration without a running Space.
    """

    def __init__(self, session_id: str = "local"):
        from env import EcoLogisticsEnv
        self.env = EcoLogisticsEnv(seed=42)
        self.session_id = session_id

    def reset_v2(self, task_id: str, seed: int) -> Dict:
        obs = self.env.reset(task_id=task_id, seed=seed, use_v2=True)
        return obs.model_dump()

    def reset_curriculum(self, seed: int) -> Dict:
        obs = self.env.reset_to_curriculum_level(seed=seed)
        return obs.model_dump()

    def curriculum_state(self) -> Dict:
        cs = self.env.get_curriculum_state()
        return {
            "current_level": cs.current_level,
            "current_task_id": cs.current_task_id(),
            "episodes_at_level": cs.episodes_at_level,
            "success_rate": cs.success_rate(),
        }

    def force_curriculum_level(self, level: int):
        self.env.force_curriculum_level(level)
        return {"ok": True, "level": level}

    def submit_plan(self, plan_dict: Dict):
        from models import AgentPlan
        plan = AgentPlan(**plan_dict)
        self.env.submit_plan(plan)
        return {"ok": True, "plan_length": len(plan.steps)}

    def submit_revised_plan(self, plan_dict: Dict):
        from models import AgentPlan
        plan = AgentPlan(**plan_dict)
        self.env.submit_revised_plan(plan)
        return {"ok": True}

    def run_chunk(self, chunk_size: Optional[int] = None) -> Dict:
        obs, rewards, done, info = self.env.run_plan_chunk(max_chunk_steps=chunk_size)
        return {
            "observation": obs.model_dump(),
            "rewards": [r.model_dump() for r in rewards],
            "done": done,
            "info": info,
        }

    def grader(self, task_id: str) -> Dict:
        return self.env.grade(task_id).model_dump()


# ─────────────────────────────────────────────────────────────────────────────
# ROLLOUT: model emits plan, env runs chunks, optionally replans
# ─────────────────────────────────────────────────────────────────────────────

def rollout_one_episode(
    client,
    generate_fn: Callable[[str, float], str],
    task_id: str,
    seed: int,
    cfg: TrainConfig,
) -> Dict[str, Any]:
    """One episode: reset → plan → chunk → maybe replan → ... → grader.

    Returns dict with: total_reward, profit, carbon, grader_score,
    valid_plans (count), num_revisions, replan_episodes (bool), task_id.
    """
    from inference import (
        build_chat_prompt,
        format_observation_prompt,
        parse_plan_or_fallback,
    )
    from models import AgentRole

    # Reset
    if cfg.use_curriculum:
        obs_dict = client.reset_curriculum(seed=seed)
        cs = client.curriculum_state()
        actual_task = cs["current_task_id"]
    else:
        obs_dict = client.reset_v2(task_id=task_id, seed=seed)
        actual_task = task_id

    # Initial plan
    user_body = format_observation_prompt(obs_dict)
    prompt = build_chat_prompt(user_body)

    completion = generate_fn(prompt, 0.7)
    plan, _, was_valid = parse_plan_or_fallback(
        completion, target_length=cfg.plan_horizon, role=AgentRole.SOLO
    )

    plan_dict = plan.model_dump()
    plan_dict["role"] = "solo"
    client.submit_plan(plan_dict)

    valid_plans = 1 if was_valid else 0
    num_revisions = 0
    total_reward_components: List[float] = []

    # Run chunks until done
    while True:
        chunk = client.run_chunk(chunk_size=cfg.replan_interval)
        rewards = chunk.get("rewards", [])
        for r in rewards:
            total_reward_components.append(r.get("total", 0.0))
        info = chunk.get("info", {})
        if chunk.get("done") or info.get("done"):
            break
        # replan? agent just continues with original plan in this baseline.
        # (a smarter agent would optionally revise here — left as future work)

    # Grade
    g = client.grader(actual_task)
    grader_score = g.get("score", 0.0)

    return {
        "task_id": actual_task,
        "seed": seed,
        "total_reward": sum(total_reward_components),
        "grader_score": grader_score,
        "valid_initial_plan": bool(was_valid),
        "num_revisions": num_revisions,
        "rewards_per_step": total_reward_components,
    }


# ─────────────────────────────────────────────────────────────────────────────
# REWARD FUNCTION: grader-only (proven non-collapsing)
# ─────────────────────────────────────────────────────────────────────────────

def make_reward_funcs(cfg: TrainConfig, client, generate_fn):
    """Build the GRPO reward function that wraps a full episode rollout."""

    # cache results per completion within a batch
    rollout_cache: Dict[str, Dict] = {}

    def grader_only_reward(prompts, completions, **kwargs):
        from models import AgentRole
        from inference import parse_plan_or_fallback

        rewards: List[float] = []

        for completion in completions:
            cache_key = completion[:1000]
            if cache_key in rollout_cache:
                rewards.append(rollout_cache[cache_key]["reward"])
                continue

            plan, _, was_valid = parse_plan_or_fallback(
                completion, target_length=cfg.plan_horizon, role=AgentRole.SOLO
            )
            if not was_valid:
                rewards.append(cfg.format_penalty_invalid)
                rollout_cache[cache_key] = {"reward": cfg.format_penalty_invalid, "valid": False}
                continue

            seed = random.randint(0, 999)
            try:
                if cfg.use_curriculum:
                    client.reset_curriculum(seed=seed)
                    cs = client.curriculum_state()
                    task_id = cs["current_task_id"]
                else:
                    client.reset_v2(task_id="net_zero_profit", seed=seed)
                    task_id = "net_zero_profit"

                plan_dict = plan.model_dump()
                plan_dict["role"] = "solo"
                client.submit_plan(plan_dict)

                done = False
                while not done:
                    chunk = client.run_chunk(chunk_size=cfg.replan_interval)
                    done = chunk.get("done") or chunk.get("info", {}).get("done", False)

                g = client.grader(task_id)
                score = g.get("score", 0.0)
                reward = score * cfg.grader_scale
            except Exception as e:
                reward = 0.0

            rewards.append(float(reward))
            rollout_cache[cache_key] = {"reward": reward, "valid": True}

        # clear cache between batches
        rollout_cache.clear()
        return rewards

    return [grader_only_reward]


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

def collect_prompts(client, cfg: TrainConfig) -> List[Dict[str, str]]:
    """Collect diverse initial-state prompts for GRPO training."""
    from inference import build_chat_prompt, format_observation_prompt

    prompts: List[Dict[str, str]] = []
    seed_lo, seed_hi = cfg.train_seed_range
    seeds = list(range(seed_lo, seed_hi))[: cfg.n_unique_prompts]

    for i, seed in enumerate(seeds):
        try:
            obs_dict = client.reset_curriculum(seed=seed) if cfg.use_curriculum else client.reset_v2(
                task_id="net_zero_profit", seed=seed
            )
            user_body = format_observation_prompt(obs_dict)
            prompt = build_chat_prompt(user_body)
            prompts.append({"prompt": prompt})
            if (i + 1) % 10 == 0:
                print(f"  collected {i+1}/{len(seeds)} prompts")
        except Exception as e:
            print(f"  prompt collection failed for seed={seed}: {e}")

    return prompts


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def main(cfg: TrainConfig):
    print("=" * 70)
    print("Eco-Logistics v2 — GRPO training")
    print("=" * 70)
    print(f"  env URL              : {cfg.env_url if not cfg.use_local_env else 'LOCAL'}")
    print(f"  base model           : {cfg.base_model}")
    print(f"  SFT warmup           : {cfg.sft_warmup_lora or 'none'}")
    print(f"  GRPO steps           : {cfg.max_steps}")
    print(f"  num_generations      : {cfg.num_generations}")
    print(f"  plan horizon         : {cfg.plan_horizon} steps")
    print(f"  replan interval      : every {cfg.replan_interval} steps")
    print(f"  curriculum           : {'enabled' if cfg.use_curriculum else 'disabled'}")
    print(f"  multi-agent          : {'enabled' if cfg.use_multiagent else 'single-agent only'}")
    print(f"  output dir           : {cfg.output_dir}")
    print()

    # Build env client
    if cfg.use_local_env:
        client = LocalEnvClient()
        print("Using LOCAL in-process env (no HTTP).")
    else:
        client = V2EnvClient(cfg.env_url)
        print(f"Using HTTP env at {cfg.env_url}")
        try:
            health_path = "/health"
            r = client._get(health_path, timeout=10)
            print(f"  env health: {r}")
        except Exception as e:
            print(f"  WARN: health check failed: {e}")

    # Force curriculum level if requested (None = let auto-advance)
    if cfg.use_curriculum:
        try:
            client.force_curriculum_level(0)
            print(f"  curriculum reset to level 0")
        except Exception as e:
            print(f"  WARN: force_curriculum_level failed: {e}")

    # Collect prompts
    print("\nCollecting training prompts...")
    prompts = collect_prompts(client, cfg)
    print(f"Collected {len(prompts)} prompts.")
    if len(prompts) < 4:
        raise RuntimeError("Need at least 4 prompts for GRPO. Check env health.")

    # Load model + tokenizer
    print("\nLoading base model + (optional) SFT warmup LoRA...")
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        raise RuntimeError("unsloth not installed. pip install unsloth")

    model_path = cfg.sft_warmup_lora if cfg.sft_warmup_lora else cfg.base_model
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=2048,
        load_in_4bit=True,
        dtype=None,
    )
    if cfg.sft_warmup_lora is None:
        # need to add LoRA adapters
        model = FastLanguageModel.get_peft_model(
            model, r=16,
            target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
            lora_alpha=16, lora_dropout=0, bias="none",
        )
    FastLanguageModel.for_training(model)
    print(f"Model loaded: {model_path}")

    # Generation function
    def generate_fn(prompt: str, temperature: float = 0.7) -> str:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=cfg.max_completion_length,
            temperature=temperature,
            do_sample=temperature > 0.0,
            top_p=0.9,
        )
        text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return text

    # GRPO trainer
    print("\nInitializing GRPOTrainer...")
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    train_ds = Dataset.from_list(prompts)

    grpo_config = GRPOConfig(
        output_dir=cfg.output_dir,
        max_prompt_length=cfg.max_prompt_length,
        max_completion_length=cfg.max_completion_length,
        per_device_train_batch_size=cfg.per_device_batch,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        num_generations=cfg.num_generations,
        learning_rate=cfg.learning_rate,
        max_steps=cfg.max_steps,
        logging_steps=5,
        save_steps=10,
        report_to="none",
        seed=42,
        remove_unused_columns=False,
    )

    reward_funcs = make_reward_funcs(cfg, client, generate_fn)

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        reward_funcs=reward_funcs,
        train_dataset=train_ds,
        tokenizer=tokenizer,
    )

    # Train
    print("\nStarting training.\n" + "=" * 70)
    trainer.train()

    # Save
    print("\n" + "=" * 70)
    print("Training complete. Saving LoRA...")
    model.save_pretrained(cfg.final_lora_dir)
    tokenizer.save_pretrained(cfg.final_lora_dir)
    print(f"✓ saved to {cfg.final_lora_dir}")

    # Final curriculum state
    try:
        cs = client.curriculum_state()
        print(f"\nFinal curriculum state: {cs}")
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--env-url", type=str, default=TrainConfig.env_url)
    p.add_argument("--local", action="store_true", help="use in-process env (no HTTP)")
    p.add_argument("--steps", type=int, default=TrainConfig.max_steps)
    p.add_argument("--num-generations", type=int, default=TrainConfig.num_generations)
    p.add_argument("--n-prompts", type=int, default=TrainConfig.n_unique_prompts)
    p.add_argument("--no-curriculum", action="store_true")
    p.add_argument("--sft-warmup-lora", type=str, default=None)
    p.add_argument("--base-model", type=str, default=TrainConfig.base_model)
    p.add_argument("--output-dir", type=str, default=TrainConfig.output_dir)
    p.add_argument("--final-lora-dir", type=str, default=TrainConfig.final_lora_dir)
    args = p.parse_args()

    cfg = TrainConfig(
        env_url=args.env_url,
        use_local_env=args.local,
        max_steps=args.steps,
        num_generations=args.num_generations,
        n_unique_prompts=args.n_prompts,
        use_curriculum=not args.no_curriculum,
        sft_warmup_lora=args.sft_warmup_lora,
        base_model=args.base_model,
        output_dir=args.output_dir,
        final_lora_dir=args.final_lora_dir,
    )
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    main(cfg)