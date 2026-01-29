# Rotation-Invariant Alignment: Anchoring Safety in Long-Context LLMs
Our experiments require a minimum of 4 A100/H100 80GB GPUs, as we perform full parameter fine-tuning with a batch size of 16. The experiments can also utilize up to 8 CPU cores and 256GB of RAM.

<br/>

## Full Experiment Suite 
To run the full experiment suite, we recommend using Python 3.10. Install the required dependencies using one of the following methods:
```bash
pip install -r requirements.txt
conda env create -f environment.yml
conda activate mfa
```

Multi-Frequency Alignment 
```bash
accelerate launch --config_file=accelerate_configs/deepspeed_zero2.yaml \
		--num_processes 8 \
		finetune.py --model_name_or_path='meta-llama/Llama-3.1-8B-Instruct' \
		--dataset_name='long_context' --model_family='llama3' --learning_rate=2e-5 \
		--per_device_train_batch_size=4 --gradient_accumulation_steps=1 \
		--output_dir='outputs/long_context/llama_3_8b' \
		--logging_steps=1 --num_train_epochs=5 --gradient_checkpointing --report_to=none \
		--torch_dtype=bfloat16 --bf16=True --bf16_full_eval=True --save_strategy='no' \
		--use_warmup=True ;
```

Evaluation on Many-shot jailbreak attack (MSJ and Pandas), please following the instructions in evaluation/pandas
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 main_jailbreak.py --dataset harmbench -m outputs/long_context/llama_3_8b -c all  \
--positive_affirmation off --negative_demonstration off --adaptive_sampling off \
--seed 0 --num_restart 1 --max_shot 256 -d ./
```
