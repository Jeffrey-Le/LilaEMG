## Commands

python preprocessing/run_pipeline.py

python assemble_dataset.py

python train_teleop.py --stage 1

python train_teleop.py --stage 2 --resume checkpoints/stage1/best.pt --no-emg-language --tag nolang

# Optional
python train_teleop.py --stage 3 --resume checkpoints/stage2_nolang/best.pt --tag nolang

python diagnose_emg_language.py --checkpoint checkpoints/stage2_nolang/best.pt --out-dir diagnostics/no_lang