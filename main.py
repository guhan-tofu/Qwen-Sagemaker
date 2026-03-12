from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from colorama import Fore
import json
from typing import List
from pydantic import BaseModel
from litellm import completion
from generated_prompt import prompt_template

import torch
print(torch.cuda.is_available())
print(torch.cuda.device_count())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")

class Record(BaseModel):
    question: str
    answer: str

class Response(BaseModel):
    records: List[Record]

def llm_call(data:str, num_records: int = 5) -> dict:
    stream = completion(
        model="ollama_chat/qwen2.5:14b",
        messages=[
            {
                "role": "user",
                "content": prompt_template(data, num_records),
            }
        ],
        stream=True,
        options={"num_predict": 2000},
        format=Response.model_json_schema()
    )
    data = ""
    for x in stream: 
        delta = x['choices'][0]["delta"]["content"]
        if delta is not None: 
            print(Fore.LIGHTBLUE_EX+ delta + Fore.RESET, end="") 
            data += delta 
    return json.loads(data)

import time

if __name__ == "__main__": 
    start_time = time.time()
    print("Starting DocumentConverter")
    converter = DocumentConverter()
    print("Converting PDF")
    doc = converter.convert("sagemaker.pdf").document
    print("Initializing chunker")
    chunker = HybridChunker()
    print("Chunking document")
    chunks = chunker.chunk(dl_doc=doc)
    print("Chunking complete")

    dataset = {}
    for i, chunk in enumerate(chunks): 
            print(Fore.YELLOW + f"Raw Text:\n{chunk.text[:300]}…" + Fore.RESET)
            enriched_text = chunker.contextualize(chunk=chunk)
            print(Fore.LIGHTMAGENTA_EX + f"Contextualized Tex:\n{enriched_text[:300]}…" + Fore.RESET)

            data = llm_call(
                enriched_text
            )
            print(json.dumps(data, indent=2))  # Debug: print the actual response
            dataset[i] = {"records": data["records"], "context": enriched_text}

    with open('tm1data.json','w') as f: 
        json.dump(dataset, f)

    end_time = time.time()
    print(f"\nTotal execution time: {end_time - start_time:.2f} seconds")