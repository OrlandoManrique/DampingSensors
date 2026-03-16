from pathlib import Path
import pandas as pd

input_dir = Path(r"C:\Users\ormo1\Documents\Sensors-data\data_acquisition\msa1_data\Good_tests")
output_dir = Path(r"C:\Users\ormo1\Documents\Sensors-data\data_acquisition\msa1_data\msa_data_csv")

output_dir.mkdir(exist_ok=True)

for xlsx_file in input_dir.glob("*.xlsx"):
    df = pd.read_excel(xlsx_file)
    csv_path = output_dir / f"{xlsx_file.stem}.csv"
    df.to_csv(csv_path, index=False)
    print(f"Converted: {xlsx_file.name}")
