#!/usr/bin/env zsh

teacher_dir='/home/ivanov.timofey51/kd_vs_hpo/experiments/checkpoints/base_check_3_arch'

teacher_11570_42="{idx: 11570, path: '${teacher_dir}/arch_11570_teachers__seed_42/arch_11570_teachers__seed_42_epoch=epoch=199-val_acc=val_acc=0.9222.ckpt'}"
teacher_11570_17="{idx: 11570, path: '${teacher_dir}/arch_11570_teachers__seed_17/arch_11570_teachers__seed_17_epoch=epoch=193-val_acc=val_acc=0.9160.ckpt'}"
teacher_11570_84="{idx: 11570, path: '${teacher_dir}/arch_11570_teachers__seed_84/arch_11570_teachers__seed_84_epoch=epoch=171-val_acc=val_acc=0.9220.ckpt'}"

teacher_8712_42="{idx: 8712, path: '${teacher_dir}/arch_8712_teachers__seed_42/arch_8712_teachers__seed_42_epoch=epoch=199-val_acc=val_acc=0.8194.ckpt'}"
teacher_8712_17="{idx: 8712, path: '${teacher_dir}/arch_8712_teachers__seed_17/arch_8712_teachers__seed_17_epoch=epoch=190-val_acc=val_acc=0.8070.ckpt'}"
teacher_8712_84="{idx: 8712, path: '${teacher_dir}/arch_8712_teachers__seed_84/arch_8712_teachers__seed_84_epoch=epoch=194-val_acc=val_acc=0.8262.ckpt'}"

teacher_1342_42="{idx: 1342, path: '${teacher_dir}/arch_1342_teachers__seed_42/arch_1342_teachers__seed_42_epoch=epoch=196-val_acc=val_acc=0.7584.ckpt'}"
teacher_1342_17="{idx: 1342, path: '${teacher_dir}/arch_1342_teachers__seed_17/arch_1342_teachers__seed_17_epoch=epoch=187-val_acc=val_acc=0.7346.ckpt'}"
teacher_1342_84="{idx: 1342, path: '${teacher_dir}/arch_1342_teachers__seed_84/arch_1342_teachers__seed_84_epoch=epoch=194-val_acc=val_acc=0.7476.ckpt'}"

run() {
  local student="$1"
  local teacher_seed="$2"
  local teachers_mapping="$3"

  uv run python -m kd_vs_hpo.common.train_pipeline \
    --multirun \
    kd=kd_one_teacher_different_seeds \
    "kd.run_name=teacher_${teacher_seed}_" \
    "kd.teachers_mapping=${teachers_mapping}" \
    "kd.student=${student}" \
    general.seed=42,17,84 \
    kd.checkpoint_dir=experiments/checkpoints/kd_one_teacher_cifar10 \
    kd.log_dir=logs/kd_one_teacher_cifar10 \
    general.dataset=cifar10 \
    general.label_noise=0.0
}

run 11570 42 "[${teacher_11570_42}]"
# run 11570 17 "[${teacher_11570_17}]"
# run 11570 84 "[${teacher_11570_84}]"

run 8712 42 "[${teacher_8712_42}]"
# run 8712 17 "[${teacher_8712_17}]"
# run 8712 84 "[${teacher_8712_84}]"

run 1342 42 "[${teacher_1342_42}]"
# run 1342 17 "[${teacher_1342_17}]"
# run 1342 84 "[${teacher_1342_84}]"
