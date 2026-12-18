import argparse
import re
from datetime import date
import pandas as pd
from datasets import load_dataset
from openai import OpenAI
from sklearn.metrics import accuracy_score, f1_score

SEED = 42 


def ask(client, model, prompt):  #this function will send the prompt to the model and recieve an answer 
    reply = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    
    return reply.choices[0].message.content or ""


def parse(reply, options): #this function parses the reply from the model and make sure its one of the options, I used AI with the found line 
    found = {w for w in re.findall(r"[a-z]+", reply.lower()) if w in options}
    return found.pop() if len(found) == 1 else "invalid"


def run(client, model, n):
    data = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train") #I load the dataset from the library to use for my testing 
    data = data.shuffle(seed=SEED).select(range(min(n, len(data)))) #this will randomize the dataset and select the number of questions specified by the user and in this case, 200
    row = []
    for i, ex in enumerate(data, 1): #I used AI to help me with looping through the dataset to send the questions to the model and get the answers
        abstract = " ".join(ex["context"]["contexts"])  
        question = f"Question: {ex['question']}\n\nReply with one word: yes, no, or maybe."
        for condition, prompt in [
            ("with abstract", f"Abstract: {abstract}\n\n{question}"),
            ("without abstract", question),
        ]:
            reply = ask(client, model, prompt)
            row.append({ #this makes a new row in the dataframe with the information used to present 
                "pubid": ex["pubid"],
                "condition": condition,
                "question": ex["question"],
                "truth": ex["final_decision"],
                "prediction": parse(reply, {"yes", "no", "maybe"}),
                "raw_reply": reply,
            })
        print("Question", i, "of", len(data))
    return pd.DataFrame(row)


def score(results, model): #this will calculate the accuracy and f1 scores 
    row = []
    for condition, g in results.groupby("condition", sort=False):
        t, p = g["truth"], g["prediction"]
        row.append({  # this will make a new row in the dataframe with the accuracy and f1 scores for each separate condition
            "condition": condition,
            "n": len(g),
            "accuracy": accuracy_score(t, p),
            "macro_f1": f1_score(t, p, labels=["yes", "no", "maybe"], average="macro", zero_division=0),
            "invalid": (p == "invalid").sum(),
        })
    table = pd.DataFrame(row).round(3)
    table["model"] = model
    table["date"] = date.today().isoformat()
    return table

def main():  #I used AI to help me with the main function. Basically what this function does is it will run the model and save the results to a csv file
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="number of questions")
    parser.add_argument("--model", default="llama3.2")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="ollama", help="only needed for a paid API")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    results = run(client, args.model, args.n)
    results.to_csv("pubmedqa_results.csv", index=False)

    table = score(results, args.model)
    table.to_csv("scores.csv", index=False)
    print("\n" + table.to_string(index=False))

    results[results.truth != results.prediction].to_csv("mistakes.csv", index=False)
    print("\nWrong answers saved to mistakes.csv")


if __name__ == "__main__":
    main()
