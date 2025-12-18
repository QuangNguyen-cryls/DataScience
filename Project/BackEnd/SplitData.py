import pandas as pd
from sklearn.model_selection import train_test_split

def split_and_save():
    df = pd.read_csv('BackEnd/DataSet/framingham_filled.csv')

    # Bước 1: Chia train+valid và test (test=10%)
    train_valid, test = train_test_split(df, test_size=0.1, stratify=df['tenyearchd'], random_state=1)

    # Bước 2: Chia train và valid (validate=20% tổng = 0.2/0.9 ~ 22.2% train_valid)
    train, valid = train_test_split(
        train_valid, test_size=(0.2/0.9), stratify=train_valid['tenyearchd'], random_state=1)

    print('Train:', train.shape)
    print('Validation:', valid.shape)
    print('Test:', test.shape)

    # Lưu file vào DataSet
    train.to_csv('BackEnd/DataSet/framingham_train.csv', index=False)
    valid.to_csv('BackEnd/DataSet/framingham_valid.csv', index=False)
    test.to_csv('BackEnd/DataSet/framingham_test_final.csv', index=False)
    print('Đã lưu train/valid/test vào DataSet/')

if __name__ == '__main__':
    split_and_save()
