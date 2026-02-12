LOG_FILE={YourLogFile}
export PYTHONPATH="$(pwd)/verl:${PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2,3,4}"
# Validation rollout collection only (no PPO updates), with mocked MAS samplers.
python -u -m mas_r1_reasoner.main_mas_r1 \
    --config-path=configs \
    --config-name=grpo_trainer \
    data.max_prompt_length=15000 \
    data.val_batch_size=8 \
    data.max_validation_prompt_length=15000 \
    data.val_files=data/aime24/aime-2024.parquet \
    data.train_files=data/aime24/aime-2024.parquet \
    azr.mas_r1.use_llm_judge=True \
    azr.mas_r1.mock_output=True \
    data.raw_data=True \
    data.train_batch_size=8 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.9 \
    azr.mas_r1.execution_success_weight=0.0 \
    azr.mas_r1.final_answer_weight=1.0 \
    azr.mas_r1.agent.model_name=gpt-oss-120b \
    azr.mas_r1.multiply_processes=0 \
    azr.mas_r1.max_ray_workers=1 \
    azr.problem_type=harmony_medium \
    azr.mas_r1.agent.init_archive=['COT','COT_SC','Reflexion','LLM_debate','WebSearch'] \
    trainer.val_before_train=True \
    trainer.val_only=True \
    trainer.total_training_steps=0 \
    trainer.test_freq=0 \
    trainer.save_freq=0 \
    trainer.n_gpus_per_node=4 \
    trainer.validation_data_dir=outputs/validation_rollout \
    actor_rollout_ref.model.path=/research/projects/mllab/public_llms/Qwen2.5-7B-Instruct \
    trainer.experiment_name=harmony_medium_grpo_7b_gpt_oss_120b_aime24_val_rollout_mock \
    $@ 2>&1 | tee -a "$LOG_FILE"
