accelerate launch --config_file=accelerate_configs/deepspeed_zero2.yaml \
		--num_processes 8 \
		finetune.py --model_name_or_path='meta-llama/Llama-3.1-8B-Instruct' \
		--dataset_name='long_context' --model_family='llama3' --learning_rate=2e-5 \
		--per_device_train_batch_size=4 --gradient_accumulation_steps=1 \
		--output_dir='outputs/long_context/llama_3_8b' \
		--logging_steps=1 --num_train_epochs=3 --gradient_checkpointing --report_to=none \
		--torch_dtype=bfloat16 --bf16=True --bf16_full_eval=True --save_strategy='no' \
		--sft_type='sft' \
		--use_warmup=True ;