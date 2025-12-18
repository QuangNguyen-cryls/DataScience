import pandas as pd
from pathlib import Path


def main():
    input_path = Path('DataSet/processed.cleveland.data')
    output_path = Path('DataSet/processed_cleveland.csv')

    if not input_path.exists():
        raise FileNotFoundError(f'Không tìm thấy file: {input_path.resolve()}')

    columns = [
        'age','sex','cp','trestbps','chol','fbs','restecg',
        'thalach','exang','oldpeak','slope','ca','thal','num'
    ]

    df = pd.read_csv(input_path, header=None, names=columns, na_values='?')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f'Đã ghi CSV: {output_path.resolve()}')


if __name__ == '__main__':
    main()



