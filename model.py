import torch
import torch.nn.functional as F
import numpy as np
from datasets import load_dataset, concatenate_datasets
from optimum.onnxruntime import ORTModelForSequenceClassification
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, pipeline, BitsAndBytesConfig

hate = load_dataset("hate_speech18")["train"].shuffle(seed=42).select(range(6000))
clickbait = load_dataset("clickbait")["train"].shuffle(seed=42).select(range(6000))
topic = load_dataset("dbpedia_14")["train"].shuffle(seed=42).select(range(6000))
irony = load_dataset("irony")["train"].shuffle(seed=42).select(range(6000))
spam = load_dataset("sms_spam")["train"].shuffle(seed=42).select(range(6000))

def add_labels(ex, task):
  ex["task"] = task
  ex["label_hate"] = -100
  ex["label_clickbait"] = -100
  ex["label_topic"] = -100
  ex["label_irony"] = -100
  ex["label_spam"] = -100

  if task == "hate": ex['label_hate'] = ex["label"]
  if task == "clickbait": ex["label_clickbait"] = ex['label']
  if task == "topic": ex['label_topic'] = ex['label']
  if task == 'irony': ex['label_irony'] = ex['label']
  if task == 'spam': ex['label_spam'] = ex['label']
  return ex

hate = hate.map(lambda x: add_labels(x, "hate"))
clickbait = clickbait.map(lambda x: add_labels(x, "clickbait"))
topic = topic.map(lambda x: add_labels(x, "topic"))
irony = irony.map(lambda x: add_labels(x, "irony"))
spam = spam.map(lambda x: add_labels(x, "spam"))

for ds in [hate, clickbait, topic, irony, spam]:
  ds = ds.remove_columns(['label'])

combined = concatenate_datasets([hate, clickbait, topic, irony, spam]).shuffle(seed=42)

print(f"Name of columns: {combined.column_names}\n")
print(f"First 2 Training data:\n\n{combined[0]}\n\n{combined[1]}")

model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

def tokenize_function(example):
  return tokenizer(example['text'], truncation=True, padding='max_length', max_length=256)

tokenized_dataset = combined.map(tokenize_function, batched=True)
tokenized_dataset = tokenized_dataset.remove_columns(['text', 'task'])
tokenized_dataset.set_format('torch')

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quant_config,
    device_map="auto"
)

model.classifier_hate = torch.nn.Linear(4096, 3)
model.classifier_clickbait = torch.nn.Linear(4096, 2)
model.classifier_topic = torch.nn.Linear(4096, 5)
model.classifier_irony = torch.nn.Linear(4096, 2)
model.classifier_spam = torch.nn.Linear(4096, 2)

model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=64,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    modules_to_save=["classifier_hate", "classifier_clickbait", "classifier_topic", "classifier_irony", "classifier_spam"]
)

model = get_peft_model(model, lora_config)

class MultiTaskTrainer(Trainer):
  def compute_loss(self, model, inputs, return_outputs=False):
    labels_hate = inputs.pop("label_hate")
    labels_clickbait = inputs.pop("label_clickbait")
    labels_topic = inputs.pop("label_topic")
    labels_irony = inputs.pop("label_irony")
    labels_spam = inputs.pop("label_spam")

    outputs = model.base_model(
        **inputs,
        output_hidden_states=True
    )
    hidden = outputs.hidden_states[-1][:, 0, :]

    loss=0
    if labels_hate.any() != -100:
      loss += F.cross_entropy(model.classifier_hate(hidden), labels_hate, ignore_index=-100)
    if labels_clickbait.any() != -100:
      loss += F.cross_entropy(model.classifier_clickbait(hidden), labels_clickbait, ignore_index=-100)
    if labels_topic.any() != -100:
      loss += F.cross_entropy(model.classifier_topic(hidden), labels_topic, ignore_index=-100)
    if labels_irony.any() != -100:
      loss += F.cross_entropy(model.classifier_irony(hidden), labels_irony, ignore_index=-100)
    if labels_spam.any() != -100:
      loss += F.cross_entropy(model.classifier_spam(hidden), labels_spam, ignore_index=-100)

    return (loss, outputs) if return_outputs else loss

training_args = TrainingArguments(
    output_dir="./multi_task_5",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    learning_rate=3e-4,
    eval_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
    fp16=True,
    report_to='none'
)

trainer = MultiTaskTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset.select(range(25000)),
    eval_dataset=tokenized_dataset.select(range(25000, 30000)),
)

print("Starting 5-task training...")
trainer.train()

trainer.save_model("./multi_task_5_final")
tokenizer.save_pretrained("./multi_task_5_final")

ort_model = ORTModelForSequenceClassification.from_pretrained(
    "./multi_task_5_final",
    export=True
)
ort_model.save_pretrained("./onnx_multi_task_5")
tokenizer.save_pretrained("./onnx_multi_task_5")

hate_labels = ["neither", "offensive", "hate"]
topic_labels = ["Company", "EducationalInstitution", "Artist", "Athlete", "OfficeHolder"]

def predict_multi_task(text):
  inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=256)
  inputs = {k: v.to(ort_model.device) for k, v in inputs.items()}

  with torch.no_grad():
    outputs = ort_model(**inputs, output_hidden_states=True)
    hidden = outputs.hidden_states[-1][:, 0, :]

  logits_hate = ort_model.model.classifier_hate(hidden)
  logits_clickbait = ort_model.model.classifier_clickbait(hidden)
  logits_topic = ort_model.model.classifier_topic(hidden)
  logits_irony = ort_model.model.classifier_irony(hidden)
  logits_spam = ort_model.model.classifier_spam(hidden)

  pred_hate = hate_labels[logits_hate.argmax().item()]
  pred_clickbait = "Clickbait" if logits_clickbait.argmax() == 1 else "Real"
  pred_topic = topic_labels[logits_topic.argmax().item()]
  pred_irony = "Ironic" if logits_irony.argmax() == 1 else "Not Ironic"
  pred_spam = "Spam" if logits_spam.argmax() == 1 else "Ham"

  return {
      "hate": pred_hate,
      "clickbait": pred_clickbait,
      "topic": pred_topic,
      "irony": pred_irony,
      "spam": pred_spam
  }

tests = [
    "You should die in a fire you worthless trash",
    "You won't believe what this celebrity did!",
    "Apple reports record profits",
    "Yeah, because politicians always tell the truth",
    "Free iPhone giveaway!!! Click now"
]

print("5-TASK PREDICTIONS (ONNX FAST):\n")
for t in tests:
  result = predict_multi_task(t)
  print(f"Text: {t}")
  print(f"→ Hate: {result['hate']} | Clickbait: {result['clickbait']} | Topic: {result['topic']} | Irony: {result['irony']} | Spam: {result['spam']}\n")
