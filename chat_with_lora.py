from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, PeftConfig

# Path to your adapter
adapter_path = "./complete_checkpoint"

# Load the PEFT config (this contains info like base model name)
peft_config = PeftConfig.from_pretrained(adapter_path)

# Load the base model (same as used during training)
model = AutoModelForCausalLM.from_pretrained(
    peft_config.base_model_name_or_path,
    device_map="auto",
    trust_remote_code=True
)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(peft_config.base_model_name_or_path, trust_remote_code=True)

# Load LoRA adapter into base model
model = PeftModel.from_pretrained(model, adapter_path)

# Optional: merge LoRA weights into base model for export/inference
# model = model.merge_and_unload()

model.eval()

# Sample inference
prompt = "Where does Amazon SageMaker upload the finetuned model by default?"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=200)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
