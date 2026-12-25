# 项目文件与符号索引

2026-11-20：第三创新点研究文档统一为 [历史验证与结果总记录](../第三创新点研究方案/01_历史验证与结果总记录.md) 和 [当前方案](../第三创新点研究方案/02_当前方案_先验证候选动作评分.md)。旧分散分析与实验 README 已合并，运行中间文件已清理，紧凑结果保存在研究目录的 `留存数据/`。

当前第三点冻结已有模型，先验证候选动作评分，再决定是否研究按需纠正。注意力/去噪/多模态/原子任务步长实验的最新结果以总记录为准。论文和前两项完成版本保持原样。

2026-10-28 增量更新：`SwinModel/runners/train.py` 的正常与批级续训 DataLoader 均在代码内设置 prefetch_factor=1（num_workers=0 时为 None），未新增 YAML/CLI 参数。保留用户已有 pin_memory 默认 False 改动。

2026-10-28 增量更新：B/32 两阶段训练配置按当前 B/16 对应 YAML 对齐，统一 obs_horizon=2、15 epochs，batch/workers 分别为第一阶段32/2、第二阶段10/3；save_name=Swin-ViT-B-32，第二阶段初始化指向相应第一阶段best权重。下方两项快照已刷新；训练器与评测Agent未修改。

2026-10-22 增量更新：评测支持 `--eval_tag` 和 `--action_horizon`，新增任务切换时重置模型队列的 `evaluation_calvin_task_reset.py`。评测参数及重放方式见根目录 README。

下方是 2026-10-20 生成、随后部分更新的源码定位快照，数量与哈希不是本次工作区重新全量扫描结果；已移除此次删除文档及原已不存在 TODO 的索引行。工程上下文见 [PROJECT_MEMORY.md](PROJECT_MEMORY.md)。

## 扫描概况

共 271 个文本文件；.bat: 1、.json: 1、.md: 5、.py: 168、.sh: 1、.txt: 13、.yaml: 82。

## 代码与配置

| 文件 | 行数 | SHA256 前缀 | 定义/配置线索 |
| --- | ---: | --- | --- |
| `tests/test_evaluation_action_horizon.py` | 82 | `d87645a1be1d` | ActionHorizonTests@17 |
| `tests/test_evaluation_task_reset.py` | 184 | `0235c82d3c89` | CounterEnv@17; Oracle@32; prepared_agent@42; TaskResetTests@52 |
| `evaluation_calvin_task_reset.py` | 92 | `526fc1a4583f` | eval_one_epoch_calvin@24; evaluate_policy@30; evaluate_policy_parallel@35; evaluate_sequence@40; rollout@45; _eval_cache_meta@51; main@56 |
| `tests/check_calvin_reproducibility.py` | 103 | `122b962bb304` | main@17; compare_traces@90 |
| `tests/test_evaluation_reproducibility.py` | 159 | `195ab2b19662` | Fusion@20; Denoiser@25; small_agent@30; observation@52; EvaluationReproducibilityTests@59 |
| `evaluation_runtime.py` | 185 | `71935fb97998` | sequence_seed@25; validate_rollout_protocol@30; configure_determinism@35; make_env@54; reset_environment@61; SequenceTrace@88; rollout@131; evaluate_sequence@168 |
| `benchmark_agent.py` | 78 | `56ef2086b458` | make_dummy_obs@8; benchmark_agent@30 |
| `calvin_agent/__init__.py` | 10 | `525913e5a04f` | 包初始化/模块级代码 |
| `calvin_agent/datasets/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `calvin_agent/datasets/base_dataset.py` | 285 | `d8c8533f94c4` | get_validation_window_size@23; BaseDataset@39 (__init__, __getitem__, _get_sequences, _load_episode, _get_window_size, __len__, _get_pad_size, _pad_sequence, _pad_with_repetition, _pad_with_zeros, _add_language_info) |
| `calvin_agent/datasets/calvin_data_module.py` | 122 | `b4f05409997f` | CalvinDataModule@21 (__init__, prepare_data, setup, train_dataloader, val_dataloader) |
| `calvin_agent/datasets/disk_dataset.py` | 153 | `f591bed0fcaa` | load_pkl@14; load_npz@19; DiskDataset@23 (__init__, _get_episode_name, _load_episode, _build_file_indices_lang, _build_file_indices) |
| `calvin_agent/datasets/random.py` | 59 | `04b21234cc06` | RandomDataset@10 (__init__, __getitem__, __len__); RandomDataModule@38 (__init__, train_dataloader, val_dataloader, len_train, len_valid) |
| `calvin_agent/datasets/shm_dataset.py` | 71 | `1e5805e48269` | ShmDataset@11 (__init__, setup_shm_lookup, _load_episode) |
| `calvin_agent/datasets/utils/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `calvin_agent/datasets/utils/episode_utils.py` | 233 | `bf1c0dd38dfd` | process_state@14; process_rgb@62; process_depth@91; process_actions@121; process_language@143; get_state_info_dict@153; load_dataset_statistics@171; lookup_naming_pattern@211 |
| `calvin_agent/datasets/utils/shared_memory_utils.py` | 333 | `4e9230cb10cf` | gather_results@22; check_shm_lookup_exists@42; save_shm_lookup@60; load_shm_lookup@73; SharedMemoryLoader@87 (__init__, _worker_process, load_data_in_shared_memory, _init_shmem, _zip_sequence, _get_episode_name); delete_shm@308; SignalCallback@324 (on_fit_start) |
| `calvin_agent/evaluation/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `calvin_agent/evaluation/evaluate_policy.py` | 256 | `5200feaa6645` | get_epoch@42; make_env@48; CustomModel@57 (__init__, reset, step); evaluate_policy@79; evaluate_sequence@124; rollout@147; main@182 |
| `calvin_agent/evaluation/evaluate_policy_singlestep.py` | 105 | `f4ae46e7a69e` | evaluate_policy_singlestep@14; rollout@34 |
| `calvin_agent/evaluation/multistep_sequences.py` | 403 | `9574bbfe1e3b` | check_condition@262; update_state@275; valid_task@282; get_sequences_for_state@291; check_sequence@323; get_sequences_for_state2@333; flatten@346; get_sequences@351 |
| `calvin_agent/evaluation/utils.py` | 275 | `012ba85864ef` | get_default_model_and_env@23; collect_plan@61; join_vis_lang@68; count_success@77; print_and_save@87; create_tsne@133; get_log_dir@146; imshow_tensor@159; print_task_log@180; temp_seed@198; get_env_state_for_initial_condition@207 |
| `calvin_agent/inference/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `calvin_agent/inference/rollouts_interactive.py` | 175 | `deecc545aafe` | get_checkpoint@18; format_sftp_path@26; test_policy@35; rollout@150 |
| `calvin_agent/inference/rollouts_training.py` | 209 | `ca214bc12353` | rollout@19; print_task_log@106; get_checkpoint@123; format_sftp_path@131; test_policy@140 |
| `calvin_agent/inference/test_policy_interactive.py` | 173 | `d911c5f89c8a` | rollout@17; print_task_log@96; get_checkpoint@109; format_sftp_path@117; test_policy@126 |
| `calvin_agent/models/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `calvin_agent/models/calvin_base_model.py` | 23 | `e59ecae5567b` | CalvinBaseModel@1 (reset, step) |
| `calvin_agent/models/decoders/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `calvin_agent/models/decoders/action_decoder.py` | 30 | `5d30d06c40e1` | ActionDecoder@7 (act, loss, loss_and_act, clear_hidden_state, _sample, forward) |
| `calvin_agent/models/decoders/logistic_policy_network.py` | 211 | `06b1a75ca95e` | log_sum_exp@16; LogisticPolicyNetwork@24 (__init__, clear_hidden_state, loss_and_act, act, loss, _setup_action_bounds, _loss, _sample, forward) |
| `calvin_agent/models/encoders/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `calvin_agent/models/encoders/goal_encoders.py` | 61 | `d9fdda0beb27` | VisualGoalEncoder@8 (__init__, forward); LanguageGoalEncoder@35 (__init__, forward) |
| `calvin_agent/models/encoders/language_network.py` | 17 | `0c6addf19e6a` | SBert@8 (__init__, forward) |
| `calvin_agent/models/mcil.py` | 566 | `dffa3aaa7461` | MCIL@18 (__init__, setup_input_sizes, configure_optimizers, lmp_train, lmp_val, training_step, compute_kl_loss, set_kl_beta, validation_step, validation_epoch_end, reset, step, load_lang_embeddings, predict_with_plan, get_pp_plan_vision, get_pp_plan_lang, on_train_epoch_start, on_train_epoch_end, on_validation_epoch_start, on_validation_epoch_end) |
| `calvin_agent/models/perceptual_encoders/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `calvin_agent/models/perceptual_encoders/concat_encoders.py` | 81 | `19cbd6b03c4c` | ConcatEncoders@9 (__init__, latent_size, forward) |
| `calvin_agent/models/perceptual_encoders/proprio_encoder.py` | 17 | `90a28bc0e3eb` | IdentityEncoder@5 (__init__, out_features, forward) |
| `calvin_agent/models/perceptual_encoders/tactile_encoder.py` | 28 | `25cdfe70d6e6` | TactileEncoder@7 (__init__, forward) |
| `calvin_agent/models/perceptual_encoders/vision_network.py` | 96 | `7a8172b0394c` | VisionNetwork@11 (__init__, forward, calc_out_size); SpatialSoftmax@62 (__init__, forward) |
| `calvin_agent/models/perceptual_encoders/vision_network_gripper.py` | 50 | `763c310acf75` | nature_cnn@8; VisionNetwork@22 (__init__, forward) |
| `calvin_agent/models/plan_encoders/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `calvin_agent/models/plan_encoders/plan_proposal_net.py` | 51 | `8cd1d448a992` | PlanProposalNetwork@11 (__init__, forward, __call__) |
| `calvin_agent/models/plan_encoders/plan_recognition_net.py` | 48 | `c8dbcca62b16` | PlanRecognitionNetwork@11 (__init__, forward, __call__) |
| `calvin_agent/rollout/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `calvin_agent/rollout/rollout.py` | 408 | `f157423dccfb` | log_rank_0@19; select_first@26; select_balanced@33; select_longest@41; get_video_tag@53; Rollout@57 (__init__, on_validation_start, on_validation_batch_end, on_validation_epoch_end, build_task_dict, env_rollouts, get_task_info_of_batch, on_save_checkpoint, on_load_checkpoint) |
| `calvin_agent/rollout/rollout_long_horizon.py` | 229 | `d6cfd3baa2c1` | log_rank_0@21; divide_across_ranks@28; sequences_for_rank@39; gather_results@53; get_video_tag@64; RolloutLongHorizon@70 (__init__, on_validation_start, on_validation_epoch_end, evaluate_policy, evaluate_sequence, rollout) |
| `calvin_agent/rollout/rollout_video.py` | 264 | `384024b435bd` | _unnormalize@21; delete_tmp_video@25; add_modality@32; RolloutVideo@36 (__init__, new_video, draw_outcome, new_subtask, update, add_goal_thumbnail, add_language_instruction, write_to_tmp, _empty_cache, log, _log_videos_to_tb, _plot_video_tb, _log_videos_to_wandb, _log_videos_to_file, _prepare_video) |
| `calvin_agent/training.py` | 165 | `3183adfd0b91` | train@26; setup_callbacks@71; setup_logger@85; modify_argv_hydra@108; is_multi_gpu_training@134; log_rank_0@159 |
| `calvin_agent/utils/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `calvin_agent/utils/automatic_lang_annotator_mp.py` | 365 | `46175ee6070f` | merge_data@27; Annotator@47 (__init__, create_folders, compute_val_embeddings, init_vars, on_validation_start, on_train_start, on_validation_batch_end, on_train_batch_end, on_train_epoch_end, on_validation_epoch_end, save_and_postprocess, check_done, select_env, annotate, label_seq); LangAnnotationModel@316 (__init__, on_train_batch_start, training_step, validation_step, configure_optimizers); main@337 |
| `calvin_agent/utils/compute_proprioception_statistics.py` | 80 | `b93ea9752370` | main@13 |
| `calvin_agent/utils/create_splits.py` | 101 | `79a2cedc5042` | slice_split@14; main@29 |
| `calvin_agent/utils/data_visualization.py` | 47 | `453b483a0f80` | visualize@14; train@33 |
| `calvin_agent/utils/dataset_task_statistics.py` | 63 | `76a22e1e45ae` | count_tasks@12; compute_dataset_statistics@28 |
| `calvin_agent/utils/kl_callbacks.py` | 80 | `8178b64b3b4c` | sigmoid@5; KLSchedule@9 (__init__, on_train_epoch_start, _anneal_fn); KLConstantSchedule@28 (__init__, on_train_epoch_start, _anneal_fn); KLSigmoidSchedule@39 (_anneal_fn); KLLinearSchedule@52 (_anneal_fn) |
| `calvin_agent/utils/language_annotator.py` | 86 | `b9ea2f2a2f63` | main@16 |
| `calvin_agent/utils/relabel_with_new_lang_model.py` | 57 | `ee5867a40477` | main@21 |
| `calvin_agent/utils/transforms.py` | 63 | `d394a3630681` | ScaleImageTensor@4 (__call__); NormalizeVector@18 (__init__, __call__, __repr__); AddGaussianNoise@34 (__init__, __call__, __repr__); AddDepthNoise@47 (__init__, __call__, __repr__) |
| `calvin_agent/utils/utils.py` | 176 | `27addcadabb7` | timeit@16; get_git_commit_hash@31; get_checkpoints_for_epochs@43; get_all_checkpoints@51; get_last_checkpoint@64; info_cuda@72; info_packages@81; nice_print@91; print_system_env_info@110; get_portion_of_batch_ids@120; add_text@141; format_sftp_path@169 |
| `calvin_agent/utils/visualizations.py` | 36 | `e253f806c5d1` | visualize_temporal_consistency@12 |
| `calvin_agent/utils/visualize_annotations.py` | 128 | `e064ccbc4069` | generate_single_seq_gif@17; generate_all_seq_gifs@52; load_data@65; plot_and_save_gifs@76; generate_task_id@88; visualize_embeddings@94; main@120 |
| `calvin_agent/visualization/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `calvin_agent/visualization/tsne_plot.py` | 141 | `1266adef8644` | plotly_fig2array@21; TSNEPlot@29 (__init__, on_validation_batch_end, on_validation_epoch_end, _get_tsne, _create_tsne_figure, _log_figure, _create_task_labels) |
| `calvin_agent/wrappers/calvin_env_wrapper.py` | 110 | `cc5e7a7120f2` | CalvinEnvWrapper@16 (__init__, set_egl_device, transform_observation, step, reset, get_info, get_obs) |
| `calvin_models/Calvin.egg-info/dependency_links.txt` | 1 | `7eb70257593d` | 依赖清单 |
| `calvin_models/Calvin.egg-info/requires.txt` | 24 | `c05662e58177` | 依赖清单 |
| `calvin_models/Calvin.egg-info/SOURCES.txt` | 64 | `2985312bba97` | 依赖清单 |
| `calvin_models/Calvin.egg-info/top_level.txt` | 1 | `ed4985a5313f` | 依赖清单 |
| `calvin_models/calvin_agent/__init__.py` | 10 | `525913e5a04f` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/datasets/__init__.py` | 0 | `e3b0c44298fc` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/datasets/base_dataset.py` | 285 | `d8c8533f94c4` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/datasets/calvin_data_module.py` | 122 | `b4f05409997f` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/datasets/disk_dataset.py` | 153 | `f591bed0fcaa` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/datasets/random.py` | 59 | `04b21234cc06` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/datasets/shm_dataset.py` | 71 | `1e5805e48269` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/datasets/utils/__init__.py` | 0 | `e3b0c44298fc` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/datasets/utils/episode_utils.py` | 233 | `bf1c0dd38dfd` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/datasets/utils/shared_memory_utils.py` | 333 | `4e9230cb10cf` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/evaluation/__init__.py` | 0 | `e3b0c44298fc` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/evaluation/evaluate_policy.py` | 256 | `5200feaa6645` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/evaluation/evaluate_policy_singlestep.py` | 105 | `f4ae46e7a69e` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/evaluation/multistep_sequences.py` | 403 | `9574bbfe1e3b` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/evaluation/utils.py` | 275 | `012ba85864ef` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/inference/__init__.py` | 0 | `e3b0c44298fc` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/inference/rollouts_interactive.py` | 175 | `deecc545aafe` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/inference/rollouts_training.py` | 209 | `ca214bc12353` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/inference/test_policy_interactive.py` | 173 | `d911c5f89c8a` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/__init__.py` | 0 | `e3b0c44298fc` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/calvin_base_model.py` | 23 | `e59ecae5567b` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/decoders/__init__.py` | 0 | `e3b0c44298fc` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/decoders/action_decoder.py` | 30 | `5d30d06c40e1` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/decoders/logistic_policy_network.py` | 211 | `06b1a75ca95e` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/encoders/__init__.py` | 0 | `e3b0c44298fc` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/encoders/goal_encoders.py` | 61 | `d9fdda0beb27` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/encoders/language_network.py` | 17 | `0c6addf19e6a` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/mcil.py` | 566 | `dffa3aaa7461` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/perceptual_encoders/__init__.py` | 0 | `e3b0c44298fc` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/perceptual_encoders/concat_encoders.py` | 81 | `19cbd6b03c4c` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/perceptual_encoders/proprio_encoder.py` | 17 | `90a28bc0e3eb` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/perceptual_encoders/tactile_encoder.py` | 28 | `25cdfe70d6e6` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/perceptual_encoders/vision_network.py` | 96 | `7a8172b0394c` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/perceptual_encoders/vision_network_gripper.py` | 50 | `763c310acf75` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/plan_encoders/__init__.py` | 0 | `e3b0c44298fc` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/plan_encoders/plan_proposal_net.py` | 51 | `8cd1d448a992` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/models/plan_encoders/plan_recognition_net.py` | 48 | `c8dbcca62b16` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/rollout/__init__.py` | 0 | `e3b0c44298fc` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/rollout/rollout.py` | 408 | `f157423dccfb` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/rollout/rollout_long_horizon.py` | 229 | `d6cfd3baa2c1` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/rollout/rollout_video.py` | 264 | `384024b435bd` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/training.py` | 165 | `3183adfd0b91` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/utils/__init__.py` | 0 | `e3b0c44298fc` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/utils/automatic_lang_annotator_mp.py` | 365 | `46175ee6070f` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/utils/compute_proprioception_statistics.py` | 80 | `b93ea9752370` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/utils/create_splits.py` | 101 | `79a2cedc5042` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/utils/data_visualization.py` | 47 | `453b483a0f80` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/utils/dataset_task_statistics.py` | 63 | `76a22e1e45ae` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/utils/kl_callbacks.py` | 80 | `8178b64b3b4c` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/utils/language_annotator.py` | 86 | `b9ea2f2a2f63` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/utils/relabel_with_new_lang_model.py` | 57 | `ee5867a40477` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/utils/transforms.py` | 63 | `d394a3630681` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/utils/utils.py` | 176 | `27addcadabb7` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/utils/visualizations.py` | 36 | `e253f806c5d1` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/utils/visualize_annotations.py` | 130 | `ebef0839e36b` | generate_single_seq_gif@18; generate_all_seq_gifs@53; load_data@67; plot_and_save_gifs@78; generate_task_id@90; visualize_embeddings@96; main@122 |
| `calvin_models/calvin_agent/visualization/__init__.py` | 0 | `e3b0c44298fc` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/visualization/tsne_plot.py` | 141 | `1266adef8644` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/calvin_agent/wrappers/calvin_env_wrapper.py` | 110 | `cc5e7a7120f2` | 与根目录同路径 calvin_agent 副本逐字节相同；参见对应索引 |
| `calvin_models/conf/annotations/new_playtable.yaml` | 405 | `088a2245a29d` | Hydra/训练配置 |
| `calvin_models/conf/annotations/new_playtable_validation.yaml` | 47 | `788b7ef3e43d` | Hydra/训练配置 |
| `calvin_models/conf/callbacks/checkpoint/lh_sr.yaml` | 8 | `3e6fed0c2289` | _target_=pytorch_lightning.callbacks.ModelCheckpoint |
| `calvin_models/conf/callbacks/checkpoint/save_all.yaml` | 5 | `266f23443e44` | _target_=pytorch_lightning.callbacks.ModelCheckpoint |
| `calvin_models/conf/callbacks/checkpoint/task_sr.yaml` | 8 | `51087f1b7244` | _target_=pytorch_lightning.callbacks.ModelCheckpoint |
| `calvin_models/conf/callbacks/checkpoint/val_action.yaml` | 7 | `de1352adb79a` | _target_=pytorch_lightning.callbacks.ModelCheckpoint |
| `calvin_models/conf/callbacks/default.yaml` | 6 | `22b91ecf2cdf` | Hydra/训练配置 |
| `calvin_models/conf/callbacks/kl_schedule/constant.yaml` | 1 | `da3024031283` | _target_=calvin_agent.utils.kl_callbacks.KLConstantSchedule |
| `calvin_models/conf/callbacks/kl_schedule/linear.yaml` | 4 | `c1704746331a` | _target_=calvin_agent.utils.kl_callbacks.KLLinearSchedule |
| `calvin_models/conf/callbacks/kl_schedule/sigmoid.yaml` | 5 | `241cd14d7cb0` | _target_=calvin_agent.utils.kl_callbacks.KLSigmoidSchedule |
| `calvin_models/conf/callbacks/rollout/default.yaml` | 21 | `16e6790a0c6e` | _target_=calvin_agent.rollout.rollout.Rollout |
| `calvin_models/conf/callbacks/rollout/tasks/new_playtable_tasks.yaml` | 60 | `662251d846ef` | _target_=calvin_env.envs.tasks.Tasks |
| `calvin_models/conf/callbacks/rollout_lh/default.yaml` | 18 | `e96c36781bfe` | _target_=calvin_agent.rollout.rollout_long_horizon.RolloutLongHorizon |
| `calvin_models/conf/callbacks/tsne_plot/default.yaml` | 6 | `f60f9bb45c1a` | _target_=calvin_agent.visualization.tsne_plot.TSNEPlot |
| `calvin_models/conf/config.yaml` | 35 | `2c7a40b5c61b` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/datasets/lang_dataset/lang.yaml` | 12 | `12fbc3047da1` | _target_=calvin_agent.datasets.disk_dataset.DiskDataset; batch_size=32; num_workers=2 |
| `calvin_models/conf/datamodule/datasets/lang_dataset/lang_shm.yaml` | 10 | `a7a662c54d3a` | _target_=calvin_agent.datasets.shm_dataset.ShmDataset; batch_size=32; num_workers=2 |
| `calvin_models/conf/datamodule/datasets/vision_dataset/vision.yaml` | 11 | `e5d36d3c7845` | _target_=calvin_agent.datasets.disk_dataset.DiskDataset; batch_size=32; num_workers=2 |
| `calvin_models/conf/datamodule/datasets/vision_dataset/vision_shm.yaml` | 10 | `b7130515e760` | _target_=calvin_agent.datasets.shm_dataset.ShmDataset; batch_size=32; num_workers=2 |
| `calvin_models/conf/datamodule/datasets/vision_lang.yaml` | 3 | `e7cf31b3c074` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/datasets/vision_lang_shm.yaml` | 3 | `4027fe863a27` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/datasets/vision_only.yaml` | 2 | `2b7ee11717d7` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/default.yaml` | 13 | `aab3cb268579` | _target_=calvin_agent.datasets.calvin_data_module.CalvinDataModule; root_data_dir="F:\\Project\\CALVIN-data\\task_ABC_D\\" |
| `calvin_models/conf/datamodule/observation_space/all_mods_abs_act.yaml` | 5 | `863cbb1d104d` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/observation_space/all_mods_rel_act.yaml` | 5 | `c7845fcb12b9` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/observation_space/lang_rgb_static_abs_act.yaml` | 5 | `f243bdfa5237` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/observation_space/lang_rgb_static_gripper_abs_act.yaml` | 5 | `928e6032b993` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/observation_space/lang_rgb_static_gripper_rel_act.yaml` | 5 | `c2fe693d88ea` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/observation_space/lang_rgb_static_rel_act.yaml` | 5 | `1c9efecd0023` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/observation_space/lang_rgb_static_robot_scene_abs_act.yaml` | 5 | `66a9d2bb9e19` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/observation_space/lang_rgb_static_tactile_abs_act.yaml` | 5 | `08d78a6b1a0c` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/observation_space/lang_rgb_static_tactile_rel_act.yaml` | 5 | `4b768ca2ed60` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/observation_space/lang_rgbd_both_abs_act.yaml` | 5 | `83289fd99dcf` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/observation_space/lang_rgbd_both_rel_act.yaml` | 5 | `cab66f09b237` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/observation_space/lang_rgbd_static_gripper_rel_act.yaml` | 5 | `903f4730a554` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/observation_space/lang_rgbd_static_robot_abs_act.yaml` | 5 | `d2b6bf540c25` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/observation_space/state_only.yaml` | 5 | `81ec7e600787` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/proprioception_dims/none.yaml` | 5 | `ab66a20cf5b2` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/proprioception_dims/robot_full.yaml` | 5 | `5502c1640bfc` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/proprioception_dims/robot_no_joints.yaml` | 5 | `79065aeb4d12` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/proprioception_dims/robot_scene.yaml` | 5 | `2b9fec26579c` | Hydra/训练配置 |
| `calvin_models/conf/datamodule/random.yaml` | 5 | `35a2ea716131` | _target_=calvin_agent.datasets.random.RandomDataModule; batch_size=16 |
| `calvin_models/conf/datamodule/transforms/play_basic.yaml` | 111 | `f990767b8082` | Hydra/训练配置 |
| `calvin_models/conf/inference/config_inference.yaml` | 16 | `cf9f125dc51f` | Hydra/训练配置 |
| `calvin_models/conf/lang_ann.yaml` | 52 | `f35b4fa15035` | Hydra/训练配置 |
| `calvin_models/conf/logger/tb_logger.yaml` | 4 | `855ab531dd4b` | _target_=pytorch_lightning.loggers.TensorBoardLogger |
| `calvin_models/conf/logger/wandb.yaml` | 7 | `8ebf25b27dd8` | _target_=pytorch_lightning.loggers.WandbLogger |
| `calvin_models/conf/loss/default.yaml` | 1 | `3d95f18f7bda` | Hydra/训练配置 |
| `calvin_models/conf/model/action_decoder/logistic.yaml` | 14 | `986349eea16d` | _target_=calvin_agent.models.decoders.logistic_policy_network.LogisticPolicyNetwork |
| `calvin_models/conf/model/default.yaml` | 14 | `f3c8955f0c6c` | _target_=calvin_agent.models.mcil.MCIL |
| `calvin_models/conf/model/language_goal/default.yaml` | 7 | `f5417bffd846` | _target_=calvin_agent.models.encoders.goal_encoders.LanguageGoalEncoder |
| `calvin_models/conf/model/language_goal/none.yaml` | 0 | `e3b0c44298fc` | Hydra/训练配置 |
| `calvin_models/conf/model/optimizer/adam.yaml` | 3 | `693db683b8f5` | _target_=torch.optim.Adam |
| `calvin_models/conf/model/optimizer/adamw.yaml` | 4 | `07cf214244b0` | _target_=torch.optim.AdamW |
| `calvin_models/conf/model/optimizer/sgd.yaml` | 4 | `4f72e8e41048` | _target_=torch.optim.SGD |
| `calvin_models/conf/model/perceptual_encoder/default.yaml` | 10 | `33b067220a7b` | _target_=calvin_agent.models.perceptual_encoders.concat_encoders.ConcatEncoders |
| `calvin_models/conf/model/perceptual_encoder/depth_gripper/default.yaml` | 1 | `f7dccead08cf` | Hydra/训练配置 |
| `calvin_models/conf/model/perceptual_encoder/depth_gripper/none.yaml` | 0 | `e3b0c44298fc` | Hydra/训练配置 |
| `calvin_models/conf/model/perceptual_encoder/depth_static/default.yaml` | 1 | `f7dccead08cf` | Hydra/训练配置 |
| `calvin_models/conf/model/perceptual_encoder/depth_static/none.yaml` | 0 | `e3b0c44298fc` | Hydra/训练配置 |
| `calvin_models/conf/model/perceptual_encoder/gripper_cam.yaml` | 10 | `9e30b4f9574b` | _target_=calvin_agent.models.perceptual_encoders.concat_encoders.ConcatEncoders |
| `calvin_models/conf/model/perceptual_encoder/proprio/identity.yaml` | 2 | `c433086b2d4f` | _target_=calvin_agent.models.perceptual_encoders.proprio_encoder.IdentityEncoder |
| `calvin_models/conf/model/perceptual_encoder/RGBD_both.yaml` | 10 | `ce12707afab8` | _target_=calvin_agent.models.perceptual_encoders.concat_encoders.ConcatEncoders |
| `calvin_models/conf/model/perceptual_encoder/static_RGB_tactile.yaml` | 10 | `276d48076887` | _target_=calvin_agent.models.perceptual_encoders.concat_encoders.ConcatEncoders |
| `calvin_models/conf/model/perceptual_encoder/static_RGBD.yaml` | 10 | `2eb79e3d83ea` | _target_=calvin_agent.models.perceptual_encoders.concat_encoders.ConcatEncoders |
| `calvin_models/conf/model/perceptual_encoder/tactile/default.yaml` | 2 | `cd7953071592` | _target_=calvin_agent.models.perceptual_encoders.tactile_encoder.TactileEncoder |
| `calvin_models/conf/model/perceptual_encoder/tactile/none.yaml` | 0 | `e3b0c44298fc` | Hydra/训练配置 |
| `calvin_models/conf/model/perceptual_encoder/vision_gripper/default.yaml` | 7 | `9134be4aac81` | _target_=calvin_agent.models.perceptual_encoders.vision_network_gripper.VisionNetwork |
| `calvin_models/conf/model/perceptual_encoder/vision_gripper/none.yaml` | 0 | `e3b0c44298fc` | Hydra/训练配置 |
| `calvin_models/conf/model/perceptual_encoder/vision_static/default.yaml` | 8 | `e7981a2f52b8` | _target_=calvin_agent.models.perceptual_encoders.vision_network.VisionNetwork |
| `calvin_models/conf/model/plan_proposal/default.yaml` | 6 | `d2acf5bd2d40` | _target_=calvin_agent.models.plan_encoders.plan_proposal_net.PlanProposalNetwork |
| `calvin_models/conf/model/plan_recognition/default.yaml` | 6 | `0b0ee69bd69e` | _target_=calvin_agent.models.plan_encoders.plan_recognition_net.PlanRecognitionNetwork |
| `calvin_models/conf/model/sbert.yaml` | 2 | `015a7bffe067` | _target_=calvin_agent.models.encoders.language_network.SBert |
| `calvin_models/conf/model/visual_goal/default.yaml` | 6 | `cee6c0bacb91` | _target_=calvin_agent.models.encoders.goal_encoders.VisualGoalEncoder |
| `calvin_models/conf/trainer/play_trainer.yaml` | 5 | `fa2590f675ef` | Hydra/训练配置 |
| `calvin_models/conf/training/default_training.yaml` | 1 | `8ab2f330ea56` | Hydra/训练配置 |
| `calvin_models/requirements.txt` | 24 | `c05662e58177` | 依赖清单 |
| `calvin_models/setup.py` | 46 | `a3bf23f7c25f` | _read@11; find_meta@18 |
| `config_path.json` | 4 | `9414c57234a7` | 本地路径配置 |
| `docs/_extracted/page_001.txt` | 83 | `159a357581cb` | 文档提取文本 |
| `docs/_extracted/page_002.txt` | 106 | `d78e8dbf1ea5` | 文档提取文本 |
| `docs/_extracted/page_003.txt` | 106 | `09c28acc4cc8` | 文档提取文本 |
| `docs/_extracted/page_004.txt` | 98 | `98d77a3841b7` | 文档提取文本 |
| `docs/_extracted/page_005.txt` | 96 | `c13c29c98e17` | 文档提取文本 |
| `docs/_extracted/page_006.txt` | 128 | `cfff0cac6baa` | 文档提取文本 |
| `docs/郜文豪-开题报告_extracted.txt` | 444 | `8faa029c6ddc` | 文档提取文本 |
| `eval_calvin_with_time.py` | 326 | `3ef24cc73746` | make_env@30; StepTimer@36; ResourceMonitor@82; eval_one_epoch_calvin@148; evaluate_policy@166; evaluate_sequence@230; print_task_statistics@252; rollout@259 |
| `eval_worker.py` | 61 | `2ff62288111b` | RemotePolicy@16; env_worker@29 |
| `evaluation_calvin.py` | 599 | `451b0d0faefa` | StepTimer@39; eval_one_epoch_calvin@76; evaluate_policy@153; _load_or_cache_sequences@226; _eval_cache_meta@247; _eval_cache_path@277; _summarize@289; _load_eval_cache@301; _save_eval_cache@327; _fresh_model_slot@344; _load_model_slot@362; _save_model_slot@367; _reset_model_slot@372; _accumulate_task_stats@379; _success_description@393; evaluate_policy_parallel@403; evaluate_sequence@528; print_task_statistics@536; rollout@542 |
| `preprocessing_val_language.py` | 102 | `be1c1e8a3b1e` | preprocessing_val_languages_bert@6; preprocessing_val_languages_clip@32 |
| `README.md` | 338 | `75811b9872e1` | RoboBERT; 当前代码结构; 三个核心入口; `SwinModel/runners/train.py`; `evaluation_calvin.py`; `eval_calvin_with_time.py`; 环境准备; 数据准备; 模型权重; 训练; 第一阶段; 第二阶段; 评测; 标准评测; 评测复现与并行环境; 每个子任务 reset 的评测入口; 延迟和资源评测; 训练恢复; 实验结果; CALVIN ABCD -> D; CALVIN ABC -> D; 可视化 |
| `requirements.txt` | 34 | `3fa730a510d0` | 依赖清单 |
| `RESEARCH_LOG.md` | 1471 | `5d803a5700ae` | SwinRobo 科研记录（编年体·图解版）; 目录; 阶段 0：RoboBERT Baseline 导入（2025-03-19）; 改动 0-1：总体架构——"语言查视觉"的融合器; 改动 0-2：语言管线——BERT 序列特征 + PerceiverResampler 压缩; 改动 0-3：动作头——ConditionalUnet1D + FiLM 条件注入; 改动 0-4：训练配置; 结果; 阶段 1：语言编码 BERT → XLNet（2025-04-03）——失败; 改动 1-1：语言塔整体替换为 XLN |
| `sparate_action_data.py` | 57 | `27e3a48f330b` | separate_data@5 |
| `SwinModel/__init__.py` | 1 | `29ccc727b390` | 包初始化/模块级代码 |
| `SwinModel/configs/read_json.py` | 7 | `1f97bb51d163` | 包初始化/模块级代码 |
| `SwinModel/configs/train/ABC_Swin_MultiModlity_first.yaml` | 31 | `41162c3eb275` | training_mode="first"; dataset_name="D_D"; batch_size=128; num_workers=16; diffusion_model="Swin"; fusion_mode="gated_cross_attention"; pred_horizon=16; obs_horizon=2; num_epochs=20 |
| `SwinModel/configs/train/ABC_Swin_MultiModlity_second.yaml` | 31 | `1957c55a8d06` | training_mode="second"; dataset_name="D_D"; batch_size=64; num_workers=8; diffusion_model="Swin"; fusion_mode="gated_cross_attention"; pred_horizon=16; obs_horizon=2; num_epochs=20; checkpoint="./ckpt/Swin_gated_cross_attention/best_model-first-D_D-Swin.pt" |
| `SwinModel/configs/train/D_Swin_MultiModlity_first.yaml` | 25 | `ca99639d5b6a` | training_mode="first"; dataset_name="D_D"; batch_size=32; num_workers=2; diffusion_model="Swin"; fusion_mode="gated_cross_attention"; pred_horizon=16; obs_horizon=2; num_epochs=10 |
| `SwinModel/configs/train/D_Swin_MultiModlity_first_ViT32.yaml` | 25 | `b64b57b86a74` | training_mode="first"; dataset_name="D_D"; batch_size=32; num_workers=2; diffusion_model="Swin"; fusion_mode="gated_cross_attention"; pred_horizon=16; obs_horizon=2; num_epochs=15; save_name="Swin-ViT-B-32" |
| `SwinModel/configs/train/D_Swin_MultiModlity_second.yaml` | 24 | `2222e977af92` | training_mode="second"; dataset_name="D_D"; batch_size=10; num_workers=3; diffusion_model="Swin"; fusion_mode="gated_cross_attention"; pred_horizon=16; obs_horizon=2; num_epochs=15; checkpoint="./ckpt/Swin_gated_cross_attention/best_model-first-D_D-Swin.pt" |
| `SwinModel/configs/train/D_Swin_MultiModlity_second_ViT32.yaml` | 24 | `3daac7f14329` | training_mode="second"; dataset_name="D_D"; batch_size=10; num_workers=3; diffusion_model="Swin"; fusion_mode="gated_cross_attention"; pred_horizon=16; obs_horizon=2; num_epochs=15; save_name="Swin-ViT-B-32"; checkpoint="./ckpt/Swin_gated_cross_attention/best_model-first-D_D-Swin-ViT-B-32.pt" |
| `SwinModel/datasets/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `SwinModel/datasets/calvin/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `SwinModel/datasets/calvin/data_check.py` | 70 | `ddac42724896` | load_indices@13; process_frame@18; main@52 |
| `SwinModel/datasets/calvin/data_enhence.py` | 515 | `ca6965a69a40` | AddPepperNoise@11 (__init__, __call__); AddResizeCrop@54 (__init__, __call__); AddRotation@65 (__init__, __call__); EnhenceSequence@76 (__init__, __call__); AddAffine@103 (__init__, __call__); QuadrantShuffle@114 (__init__, __call__); my_mixup@160; MySequenceAffine@176 (__init__, set_params, ex); MySequenceColorJitter@238 (__init__, _check_input, set_params, ex); MySequenceRanResizedCrop@315 (__init__, set_params, ex); KeepCriticalColor@402 (__init__, find_mask, recover_critical_color); MyRandomTranslation@446 (__init__, set_params, ex) |
| `SwinModel/datasets/calvin/data_random.py` | 395 | `7ada7b45632f` | CalvinDataset@24 (__init__, _load_image_frame, __len__, __getitem__) |
| `SwinModel/datasets/calvin/show_data.py` | 118 | `18b45be1680b` | array_to_image@22; process_range@61 |
| `SwinModel/datasets/pretrain/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `SwinModel/datasets/pretrain/pretrain_data_random.py` | 182 | `e74bc23da44e` | PretrainCalvinDataset@19 (__init__, __len__, __getitem__) |
| `SwinModel/docs/change.md` | 811 | `18c6fc7f704c` | 模态融合; 单一模态; depth cat; depth add; 交叉注意力融合; 动作头; 原：Unet1D diffusion; DiT; ; ---------------------------; EMA 工具; ---------------------------; import copy; class EMAHelper:; def __init__(self, model: nn.Module, decay: float = 0.999, device: torch.device = None): |
| `SwinModel/experiments/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `SwinModel/experiments/AdaGN_Attention.py` | 503 | `cd66df7df6c0` | Downsample1d@7 (__init__, forward); Upsample1d@16 (__init__, forward); SinusoidalPosEmb@26 (__init__, forward); Conv1dBlock@41 (__init__, forward); AdaptiveGroupNorm1d@61 (__init__, forward); Attention1d@78 (__init__, forward); ConditionalResidualBlock1D@105 (__init__, forward); ConditionalUnet1D@329 (__init__, forward) |
| `SwinModel/experiments/diffusion_modules_Swin_GLSA.py` | 785 | `4f5bbc44ac77` | SinusoidalPosEmb@17 (__init__, forward); DropPath@33 (__init__, forward); MLP1D@49 (__init__, forward); window_partition_1d@70; window_reverse_1d@89; compute_shift_attn_mask_1d@100; WindowAttention1D@124 (__init__, forward); ConditionalSwinTransformerBlock1D@195 (__init__, forward); PatchMerging1D@314 (__init__, forward); PatchExpand1D@340 (__init__, forward); CrossAttention1D@369 (__init__, forward); ConditionalSwinGLSABlock1D@404 (__init__, forward); BasicLayer1D@555 (__init__, forward); ConditionalSwinUnet1D@604 (__init__, forward) |
| `SwinModel/experiments/Discretizer_modules.py` | 172 | `4d3591a2d1e9` | VectorQuantizer@9 (__init__, forward, get_codebook_entry); ActionDiscretizer@57 (__init__, forward, encode, decode); TransformerActionPredictor@106 (__init__, forward) |
| `SwinModel/experiments/model_test.py` | 44 | `edbaf0c1c4d6` | 包初始化/模块级代码 |
| `SwinModel/experiments/my_transformer_agent.py` | 254 | `61d76b0fbec4` | GPTAgent@19 (__init__, step, reset); AgentDebug@231 (__init__, step, reset); ActorDebug@247 (__init__); TokenizerDebug@252 (__init__) |
| `SwinModel/experiments/test.py` | 314 | `e6fe724f724d` | 包初始化/模块级代码 |
| `SwinModel/experiments/VQEMA.py` | 202 | `ced4e9d55601` | VectorQuantizerEMA@5 (__init__, forward, decode); MaskBitActionHeadEMA@101 (__init__, forward, decode_tokens, generate) |
| `SwinModel/inference/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `SwinModel/inference/transformer_agent.py` | 406 | `26c678f35d71` | GPTAgent@27; AgentDebug@385; ActorDebug@400; TokenizerDebug@404 |
| `SwinModel/inference/transformer_agent_DPM.py` | 231 | `159ee552dae7` | GPTAgent@24 (__init__, step, reset); AgentDebug@209 (__init__, step, reset); ActorDebug@224 (__init__); TokenizerDebug@229 (__init__) |
| `SwinModel/legacy/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `SwinModel/legacy/my_train_fp16.py` | 367 | `0f2fa69af8a2` | train@27 |
| `SwinModel/legacy/my_training.py` | 291 | `2eb931d95584` | train@27 |
| `SwinModel/legacy/train_Core_Set_Selection.py` | 472 | `720ed4649cfe` | HardSampleBuffer@33 (__init__, update, sample); select_core_set@124; TaskAdaptiveSampler@191 (__init__, __iter__, __len__); IndexedDataset@226 (__init__, __len__, __getitem__); train@240; parse_args@455 |
| `SwinModel/legacy/training.py` | 286 | `5f4c73164a80` | train@38 |
| `SwinModel/legacy/training_second.py` | 387 | `39c039b7f6df` | save_rng_state@30; load_rng_state@41; train@52 |
| `SwinModel/models/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `SwinModel/models/common/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `SwinModel/models/common/my_utils.py` | 54 | `b64d18b0349b` | get_parameter_number@1; lang_to_embed@7; remove_prefix@40 |
| `SwinModel/models/common/positional_encoding.py` | 33 | `c88cdc75ce3d` | PositionalEncoding@5 (__init__, forward) |
| `SwinModel/models/common/src/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `SwinModel/models/common/src/factory.py` | 141 | `cec4b97b67a6` | create_model_and_transforms@11; _infer_decoder_layers_attr_name@122 |
| `SwinModel/models/common/src/flamingo.py` | 338 | `62af9a0085cc` | Flamingo@17 (__init__, forward, generate, _encode_vision_x, wrap_fsdp, _condition_media_locations, cache_media, uncache_media) |
| `SwinModel/models/common/src/flamingo_lm.py` | 191 | `c820a71d5c1a` | FlamingoLayer@6 (__init__, clone_parameters, is_conditioned, condition_vis_x, condition_media_locations, condition_use_cached_media, forward); FlamingoLMMixin@86 (set_decoder_layers_attr_name, _get_decoder_layers, _set_decoder_layers, init_flamingo, init_flamingo_layers, forward, is_conditioned, clone_parameters, clear_conditioned_layers) |
| `SwinModel/models/common/src/helpers.py` | 279 | `884a01384274` | exists@11; FeedForward@15; PerceiverAttention@25 (__init__, forward); PerceiverResampler@68 (__init__, forward); MaskedCrossAttention@136 (__init__, forward); GatedCrossAttentionBlock@236 (__init__, forward) |
| `SwinModel/models/common/src/utils.py` | 48 | `b165ec8bd623` | extend_instance@1; getattr_recursive@10; setattr_recursive@24; apply_with_stopping_condition@34 |
| `SwinModel/models/diffusion/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `SwinModel/models/diffusion/diffusion_modules.py` | 241 | `dbe7fbc93bb2` | Downsample1d@6 (__init__, forward); Upsample1d@14 (__init__, forward); SinusoidalPosEmb@22 (__init__, forward); Conv1dBlock@36 (__init__, forward); ConditionalResidualBlock1D@53 (__init__, forward); ConditionalUnet1D@102 (__init__, forward) |
| `SwinModel/models/diffusion/diffusion_modules_Swin.py` | 593 | `0733f20c9d74` | SinusoidalPosEmb@17 (__init__, forward); DropPath@33 (__init__, forward); MLP1D@50 (__init__, forward); window_partition_1d@71; window_reverse_1d@90; compute_shift_attn_mask_1d@101; WindowAttention1D@129 (__init__, forward); ConditionalSwinTransformerBlock1D@202 (__init__, forward); PatchMerging1D@321 (__init__, forward); PatchExpand1D@347 (__init__, forward); BasicLayer1D@374 (__init__, forward); ConditionalSwinUnet1D@418 (__init__, forward) |
| `SwinModel/models/diffusion/DiT.py` | 191 | `9494d913fe81` | SinusoidalPosEmb@9 (__init__, forward); AdaLayerNorm@27 (__init__, forward); TransformerBlock@44 (__init__, forward); ConditionalDiT1D@90 (__init__, forward) |
| `SwinModel/models/fusion/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `SwinModel/models/fusion/ModalityFusioner.py` | 372 | `2e65557424a6` | resolve_fusion_mode@23; ModalityFusioner@37 (__init__, configure_vision_encoder_trainability, _make_attention, _encode_visual_tokens, _cross_attention, _fuse_visual_tokens, forward); LanguageConnecter@260 (__init__, forward); DiffusionActionModel@282 (__init__, forward) |
| `SwinModel/run_train.bat` | 19 | `170fb2634942` | 训练启动脚本 |
| `SwinModel/runners/__init__.py` | 0 | `e3b0c44298fc` | 包初始化/模块级代码 |
| `SwinModel/runners/train.py` | 450 | `40755a98e38a` | save_rng_state@37; load_rng_state@48; train@60 |
| `SwinModel/train.sh` | 13 | `2121d13631fd` | 训练启动脚本 |

## 文档原件与非源码产物

- `docs/SwinRobo.pdf`：6 页论文，内容已直接抽取并与现有提取文本核对。
- `docs/郜文豪-开题报告.doc`：旧 Word 文档；本次阅读其现有配套文本提取，未做版式审查。
- `assets/`：4 个机器人操作 GIF；README 引用的部分 PNG 在当前文件清单中不存在。
- `SwinModel/ckpt/`、`SwinModel/log/`：当前本地模型和训练记录；未在本次加载、解析。
- `SwinModel/clip_ckpt/`：本地 OpenCLIP 权重目录，外部大文件依赖。
- `dataset_wo_image/`：ABC_D、ABCD_D、D_D 动作 pickle。
- `eval_sequences_1000.pt`：标准评测序列缓存；本次未反序列化。

## 校验范围

所有列出的 Python 文件均完成 AST 解析；这是静态语法/结构扫描，不代表 import、模型数值正确性或训练评测通过。
