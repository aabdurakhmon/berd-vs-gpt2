import os
import time

import gradio as gr
import pandas as pd
import torch
from dotenv import load_dotenv
from openai import OpenAI
from transformers import AutoModelForSequenceClassification, AutoTokenizer

device = "mps" if torch.backends.mps.is_available() else "cpu"

# ---------- Дообученные модели (BERT, GPT-2) ----------

def load(folder):
    tok = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder).to(device).eval()
    return tok, model


MODELS = {
    "BERT": load("models/bert-final"),
    "GPT-2": load("models/gpt2-final"),
}


def predict_finetuned(name, text):
    tok, model = MODELS[name]
    t0 = time.time()
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=64).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    top = torch.topk(probs, 3)
    ms = (time.time() - t0) * 1000
    result = {model.config.id2label[i.item()]: p.item() for p, i in zip(top.values, top.indices)}
    return result, f"{ms:.0f} мс"


# ---------- Большие модели по промпту (few-shot, как в экспериментах) ----------

train_full = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
labels = sorted(train_full["category"].unique())

examples = (
    train_full.groupby("category")
    .sample(n=3, random_state=42)
    .sort_values("category")
)
SYSTEM_PROMPT_FS = (
    "You classify bank customer messages into exactly one category.\n"
    "Here is one example message for each allowed category:\n"
    + "\n".join(f"{row.text} -> {row.category}" for row in examples.itertuples())
    + "\nAnswer with the category name only, exactly as written above."
)

local_client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

load_dotenv(".env")
api_key = os.environ.get("OPENAI_API_KEY")
api_client = OpenAI(api_key=api_key) if api_key else None

PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.10, 0.01, 0.50  # $ за 1 млн токенов, gpt-6-luna


def format_answer(answer):
    mark = "" if answer in labels else "  (нет в списке категорий)"
    return answer + mark


def predict_gptoss(text):
    t0 = time.time()
    try:
        response = local_client.chat.completions.create(
            model="gpt-oss:20b",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_FS},
                {"role": "user", "content": text},
            ],
            temperature=0,
            reasoning_effort="low",
            max_tokens=1000,
        )
    except Exception as e:
        return f"Ошибка: Ollama не отвечает ({type(e).__name__})", "—"
    answer = (response.choices[0].message.content or "").strip()
    return format_answer(answer), f"{time.time() - t0:.1f} с"


def predict_luna(text):
    if api_client is None:
        return "Нет ключа OPENAI_API_KEY в .env", "—", "—"
    t0 = time.time()
    try:
        response = api_client.chat.completions.create(
            model="gpt-6-luna",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_FS},
                {"role": "user", "content": text},
            ],
            max_completion_tokens=1000,
        )
    except Exception as e:
        return f"Ошибка API ({type(e).__name__})", "—", "—"
    seconds = time.time() - t0
    answer = (response.choices[0].message.content or "").strip()
    usage = response.usage
    cached = usage.prompt_tokens_details.cached_tokens if usage.prompt_tokens_details else 0
    cost = ((usage.prompt_tokens - cached) * PRICE_IN + cached * PRICE_CACHED
            + usage.completion_tokens * PRICE_OUT) / 1_000_000
    return format_answer(answer), f"{seconds:.1f} с", f"${cost:.5f}"


# ---------- Логика страницы ----------

def predict_all(text, use_luna):
    bert_res, bert_ms = predict_finetuned("BERT", text)
    gpt2_res, gpt2_ms = predict_finetuned("GPT-2", text)
    oss_ans, oss_time = predict_gptoss(text)
    if use_luna:
        luna_ans, luna_time, luna_cost = predict_luna(text)
    else:
        luna_ans, luna_time, luna_cost = "выключено", "—", "—"
    return (bert_res, bert_ms, gpt2_res, gpt2_ms,
            oss_ans, oss_time, luna_ans, luna_time, luna_cost)


def random_example():
    row = test.sample(1).iloc[0]
    return row["text"], row["category"]


with gr.Blocks(title="Классификация обращений клиентов банка") as demo:
    gr.Markdown("## Классификация обращений клиентов банка")

    text = gr.Textbox(label="Обращение клиента (на английском)")
    true_label = gr.Textbox(label="Правильная категория (для обращений из теста)", interactive=False)

    with gr.Row():
        random_btn = gr.Button("Случайное обращение")
        predict_btn = gr.Button("Определить категорию", variant="primary")
    use_luna = gr.Checkbox(label="Спрашивать gpt-6-luna (платно, через API OpenAI)", value=False)

    gr.Markdown("### Дообученные модели")
    with gr.Row():
        with gr.Column():
            bert_out = gr.Label(label="BERT: топ-3")
            bert_time = gr.Textbox(label="Время BERT")
        with gr.Column():
            gpt2_out = gr.Label(label="GPT-2: топ-3")
            gpt2_time = gr.Textbox(label="Время GPT-2")

    gr.Markdown("### Большие модели по промпту (few-shot)")
    with gr.Row():
        with gr.Column():
            oss_out = gr.Textbox(label="gpt-oss-20b (локально): ответ")
            oss_time = gr.Textbox(label="Время gpt-oss-20b")
        with gr.Column():
            luna_out = gr.Textbox(label="gpt-6-luna (API): ответ")
            luna_time = gr.Textbox(label="Время gpt-6-luna")
            luna_cost = gr.Textbox(label="Стоимость запроса")

    random_btn.click(random_example, outputs=[text, true_label])
    text.input(lambda: "", outputs=true_label)
    predict_btn.click(
        predict_all,
        inputs=[text, use_luna],
        outputs=[bert_out, bert_time, gpt2_out, gpt2_time,
                 oss_out, oss_time, luna_out, luna_time, luna_cost],
    )

demo.launch()
