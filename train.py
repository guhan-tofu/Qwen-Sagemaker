from datasets import load_dataset
from colorama import Fore
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, prepare_model_for_kbit_training
import torch

def format_chat_template(batch, tokenizer):
    system_prompt =  """You are a helpful, honest and harmless assitant designed to help engineers. Think through each question logically and provide an answer. Don't make things up, if you're unable to answer a question advise the user that you're unable to answer as it is outside of your scope."""
    samples = []
    questions = batch["question"]
    answers = batch["answer"]
    for i in range(len(questions)):
        row_json = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": questions[i]},
            {"role": "assistant", "content": answers[i]}
        ]
        tokenizer.chat_template = "{% set loop_messages = messages %}{% for message in loop_messages %}{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim + '<|eot_id|>' %}{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}{{ content }}{% endfor %}{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"
        text = tokenizer.apply_chat_template(row_json, tokenize=False)
        samples.append(text)
    return {
        "instruction": questions,
        "response": answers,
        "text": samples
    }

if __name__ == "__main__":
    
    dataset = load_dataset("data", split='train')
    print(Fore.YELLOW + str(dataset[2]) + Fore.RESET)

    base_model = "Qwen/Qwen2.5-1.5B"
    tokenizer = AutoTokenizer.from_pretrained(
        base_model, 
        trust_remote_code=True,
        token="your_hf_token",
    )
    if tokenizer.bos_token is None:
        tokenizer.bos_token = tokenizer.special_tokens_map.get("bos_token", "<s>")

    train_dataset = dataset.map(lambda x: format_chat_template(x, tokenizer), num_proc=1, batched=True, batch_size=10)
    print(Fore.LIGHTMAGENTA_EX + str(train_dataset[0]) + Fore.RESET)

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        device_map="cuda:0",
        quantization_config=quant_config,
        token="your_hf_token",
        cache_dir="./workspace",
    )

    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=256,
        lora_alpha=512,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    trainer = SFTTrainer(
        model,
        train_dataset=train_dataset,
        args=SFTConfig(output_dir="Qwen/Qwen2.5-1.5B-SFT", num_train_epochs=150, save_steps=2000),
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model('complete_checkpoint')
    trainer.model.save_pretrained("final_model")
