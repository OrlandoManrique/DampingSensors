from pathlib import Path
import pandas as pd

input_dir = Path(r"C:\Users\ormo1\IMU_Data")
output_dir = Path(r"C:\Users\ormo1\Documents\Sensors-data\MSA\msa1_v2\sensor_data\csv_converted")

output_dir.mkdir(exist_ok=True)

for xlsx_file in input_dir.glob("*.xlsx"):
    df = pd.read_excel(xlsx_file)
    csv_path = output_dir / f"{xlsx_file.stem}.csv"
    df.to_csv(csv_path, index=False)
    print(f"Converted: {xlsx_file.name}")
