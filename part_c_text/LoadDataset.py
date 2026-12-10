from pathlib import Path
import pandas as pd


## Load dataset
data_path= Path(__file__).resolve().parent / "data"
texts=[]
labels=[]
file_count = 0
# Loop through the 6 category folders
for category_folder in data_path.iterdir():

    if category_folder.is_dir():

        # Loop through all txt files inside the category
        for txt_file in category_folder.glob("*.txt"):

            # Read file content
            text = txt_file.read_text(encoding="utf-8")

            # Store text and its category
            texts.append(text)
            labels.append(category_folder.name)

            file_count += 1

            if file_count % 100 == 0:
                print(f"Loaded {file_count} files...")
print(f"Finished! Total files: {file_count}")

# Create DataFrame
dataset = pd.DataFrame({
    "text": texts,
    "label": labels
})

# Save to CSV
output_path = Path(__file__).resolve().parent / "processed_data"
output_path.mkdir(parents=True, exist_ok=True)

dataset.to_csv(output_path / "raw_dataset.csv", index=False, encoding="utf-8-sig")