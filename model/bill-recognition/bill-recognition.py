import torch
import re
import json
from PIL import Image
from transformers import DonutProcessor, VisionEncoderDecoderModel

MODEL_NAME = "to-be/donut-base-finetuned-invoices"
IMAGE_PATH = "invoicenoise2.jpeg"

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model + processor
processor = DonutProcessor.from_pretrained(MODEL_NAME)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
model.to(device)

# Load invoice image
image = Image.open(IMAGE_PATH).convert("RGB")

# Preprocess image
pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)

# Donut requires a task prompt
task_prompt = "<s_invoice>"
decoder_input_ids = processor.tokenizer(
    task_prompt,
    add_special_tokens=False,
    return_tensors="pt"
).input_ids.to(device)

# Generate output
outputs = model.generate(
    pixel_values,
    decoder_input_ids=decoder_input_ids,
    max_length=1024
)

# print outputs
print(processor.batch_decode(outputs))

# Decode output
sequence = processor.batch_decode(outputs)[0]
sequence = re.sub(r"<.*?>", "", sequence, count=1).strip()

data = processor.token2json(sequence)

# Convert to JSON
result = processor.token2json(sequence)

print(json.dumps(result, indent=2))