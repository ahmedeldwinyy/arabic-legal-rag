from pathlib import Path
import re

# Input and output paths
input_path = Path("data/processed/vat_law_67_2016_raw.txt")
output_path = Path("data/processed/vat_law_67_2016_clean.txt")

# Read original text
text = input_path.read_text(encoding="utf-8")

# Normalize line endings
text = text.replace("\r\n", "\n").replace("\r", "\n")

# Remove trailing spaces from each line
lines = [line.strip() for line in text.split("\n")]

# Reduce excessive blank lines
cleaned_lines = []
for line in lines:
    if line or (cleaned_lines and cleaned_lines[-1]):
        cleaned_lines.append(line)

# Save cleaned text
cleaned_text = "\n".join(cleaned_lines).strip() + "\n"
output_path.write_text(cleaned_text, encoding="utf-8")

print("Preprocessing completed.")
print(f"Original characters: {len(text)}")
print(f"Cleaned characters: {len(cleaned_text)}")
print(f"Saved to: {output_path}")