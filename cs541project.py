import argparse
import re
from datetime import date
import pandas as pd
from datasets import load_dataset
from openai import OpenAI
from sklearn.metrics import accuracy_score, f1_score
SEED = 42


def get_answer(client, model, prompt):  #this will send the prompt to the model and get the answer back from the model
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content or "" #this will return the answer from the model or an empty string if no answer


def check_answer(reply):
    words = re.findall(r"[a-z]+", reply.lower()) #Used AI to use this method 
    matches = {word for word in words if word in ["yes", "no", "maybe"]}
    if len(matches) == 1:
        return matches.pop()
    else:
        return "invalid" #this will check the reply from the model and see if it is one of the 3 options, if so it will return said option, if not returns invalid


def runtest(client, model, n):
    data = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    data = data.shuffle(seed=SEED).select(range(min(n, len(data))))
    results = []

    for i, ex in enumerate(data, 1): #this loop will go through the dataset and send the questions to the model and get the answers back from the model
        abstract = " ".join(ex["context"]["contexts"])  
        question = f"Question: {ex['question']}\n\nReply with one word: yes, no, or maybe."
        for condition in ["with abstract", "without abstract"]:
            if condition == "with abstract":
                prompt = "Abstract: " + abstract + "\n\n" + question
            else:
                prompt = question

            reply = get_answer(client, model, prompt)
            answer = check_answer(reply)
            results.append({
                "pubid": ex["pubid"],
                "condition": condition,
                "question": ex["question"],
                "truth": ex["final_decision"],
                "prediction": answer,
                "raw_reply": reply,
            })
        print("Question", i + 1, "of", len(data))
    return pd.DataFrame(results)


def calculations(results, model):
    scores = []
    for condition, group in results.groupby("condition", sort=False):
        truth = group["truth"]
        prediction = group["prediction"]
        
        scores.append({
            "condition": condition,
            "n": len(group),
            "accuracy": accuracy_score(truth, prediction),
            "macro_f1": f1_score(truth, prediction, labels=["yes", "no", "maybe"], average="macro", zero_division=0),
            "invalid": (prediction == "invalid").sum(),
        })
    table = pd.DataFrame(scores).round(3)
    table["model"] = model
    table["date"] = date.today().isoformat()
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="number of questions")
    parser.add_argument("--model", default="llama3.2")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="ollama", help="only needed for a paid API")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    results = runtest(client, args.model, args.n)
    results.to_csv("pubmedqa_results.csv", index=False)

    table = calculations(results, args.model)
    table.to_csv("scores.csv", index=False)
    print("\n" + table.to_string(index=False))

    results[results.truth != results.prediction].to_csv("mistakes.csv", index=False)
    print("\nWrong answers saved to mistakes.csv")


if __name__ == "__main__":
    main()
