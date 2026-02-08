import os
import pandas as pd
import json

# Make sure the data folder exists
os.makedirs('data', exist_ok=True)

# Load your cleaned sentiment data
df = pd.read_csv('D:\\MINI\\Marathi Lang Sentimental Analysis\\baseline_model\\Data\\tweets-train.csv')  # Update path as needed

# Mapping integer labels to text
label_map = {-1: "Negative", 0: "Neutral", 1: "Positive"}

# Output file
output_path = 'data/sentiment_llm.jsonl'

with open(output_path, 'w', encoding='utf-8') as f_out:
    for _, row in df.iterrows():
        instruction = f"Sentiment of: {row['tweet']}"
        output = label_map.get(row['label'], "Neutral")

        json_line = json.dumps({
            "instruction": instruction.strip(),
            "output": output.strip()
        }, ensure_ascii=False)

        f_out.write(json_line + '\n')

print(f"✅ JSONL file saved to {output_path}")