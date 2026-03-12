from transformers import AutoModelForCausalLM, AutoTokenizer

# Load the base model directly (without LoRA)
base_model_path = "Qwen/Qwen2.5-1.5B"  # or peft_config.base_model_name_or_path if you still want to use the adapter config

model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    device_map="auto",
    trust_remote_code=True,
)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)

model.eval()

# Sample inference
prompt = "Where does Amazon SageMaker upload the finetuned model by default?"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=200)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
