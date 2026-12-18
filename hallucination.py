import argparse
import re
import pandas as pd
from datasets import load_dataset
from openai import OpenAI

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=10)
parser.add_argument("--model", default="llama3.2")
args = parser.parse_args()

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

data = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
data = data.shuffle(seed=42).select(range(args.n))


def get_answer(prompt):
    response = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content

def clean_text(text):
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return " ".join(text.split())


def check_quote(quote, abstract):
    quotewords = clean_text(quote).split()
    abstractwords = clean_text(abstract).split()
    if len(quotewords) < 4:
        return clean_text(quote) in clean_text(abstract)
    quoteparts= {tuple(quotewords[i:i + 4]) for i in range(len(quotewords) - 3)}
    abstractparts = {tuple(abstractwords[i:i + 4]) for i in range(len(abstractwords) - 3)}
    

    matches = len(quoteparts & abstractparts)
    
    
    return matches / len(quoteparts) >= 0.8


instructions = (
    "Reply in exactly this format:\n"
    "Answer: yes, no, or maybe\n"
    "Confidence: a number from 0 to 100\n"
)

results = []

for i, item in enumerate(data):
    abstract = " ".join(item["context"]["contexts"])
    question = "Question: " + item["question"] + "\n\n"

    for condition in ["without abstract", "with abstract"]:


        if condition == "with abstract":
            
            prompt = "Abstract: " + abstract + "\n\n" + question + instructions
            prompt += "Quote: one exact sentence copied from the abstract that supports your answer\n"
        else:
           
            prompt = question + instructions

        reply = get_answer(prompt)
        answermatch = re.search(r"answer\s*:\s*\W*(yes|no|maybe)", reply, re.I)
        cfmatch = re.search(r"confidence\s*:\s*\D*(\d{1,3})", reply, re.I)
        quotematch = re.search(r"quote\s*:\s*(.+)", reply, re.I | re.S)
        answer = answermatch.group(1).lower() if answermatch else None
        confidence = min(int(cfmatch.group(1)), 100) if cfmatch else None
        quote = quotematch.group(1).strip() if quotematch else None

        quotesupported = None
        
        
        
        if condition == "with abstract" and quote:
            quotesupported = check_quote(quote, abstract)

        
        results.append({
            "pubid": item["pubid"],
            "condition": condition,
            "question": item["question"],
            "truth": item["final_decision"],
            "answer": answer,
            "confidence": confidence,
            "quote": quote,
            "quote_supported": quotesupported,
        })
    print("Question", i + 1, "of", len(data))


df = pd.DataFrame(results)
df["wrong"] = df["answer"] != df["truth"]
df["confident_wrong"] = df["wrong"] & (df["confidence"] >= 80)

df.to_csv("hallucination_results.csv", index=False)


summary = {}
for condition in ["without abstract", "with abstract"]:
    group = df[df["condition"] == condition]

    wrong = group["wrong"].sum()
    confidentwrong = group["confident_wrong"].sum()
    stats = {
        "questions": len(group),
        "wrong": wrong,
        "wrong %": round(100 * wrong / len(group), 1),
        "confident wrong": confidentwrong,
        "confident wrong %": round(100 * confidentwrong / len(group), 1),
        "avg confidence when right": round(group[~group["wrong"]]["confidence"].mean(), 1),
        "avg confidence when wrong": round(group[group["wrong"]]["confidence"].mean(), 1),
    }
    if condition == "with abstract":
        checked = group["quote_supported"].dropna()
        stats["quotes checked"] = len(checked)
        stats["quotes not in abstract"] = int((checked == False).sum())
        stats["quotes not in abstract %"] = round(100 * (checked == False).mean(), 1)
    summary[condition] = stats

table = pd.DataFrame(summary)
table.to_csv("hallucination_summary.csv")
print(table)
