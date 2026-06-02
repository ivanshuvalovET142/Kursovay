# Глава 4. Первичный анализ текстовых данных
# Датасет: SMS Spam Collection
# Цель: анализ SMS-сообщений для классификации спама

from pathlib import Path
from collections import Counter
import re

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
IMAGES_DIR = ROOT / "images"
IMAGES_DIR.mkdir(exist_ok=True, parents=True)
PROCESSED_DIR.mkdir(exist_ok=True, parents=True)


STOP_WORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "is", "are", "you", "your",
    "i", "me", "my", "it", "for", "on", "at", "this", "that", "with", "be",
    "have", "has", "was", "were", "will", "can", "do", "not"
}


def create_demo_sms_data() -> pd.DataFrame:
    """Создаёт небольшой демонстрационный набор сообщений."""
    rows = [
        ("ham", "Can you call me later?"),
        ("ham", "Meeting moved to 6 pm, see you there."),
        ("ham", "I am on my way home."),
        ("ham", "Please send me the document when you can."),
        ("ham", "Are we still meeting tomorrow?"),
        ("spam", "URGENT! Your number was selected. Call now to claim prize."),
        ("spam", "You have won a free prize. Click the link to claim it."),
        ("spam", "Free entry in a weekly competition. Text WIN now."),
        ("spam", "Congratulations! You won cash. Call this number now."),
        ("spam", "Claim your reward today. Limited offer."),
    ]
    return pd.DataFrame(rows, columns=["label", "text"])


def load_sms_data() -> pd.DataFrame:
    """Загружает SMS Spam Collection из локального файла или открытого источника."""
    txt_path = RAW_DIR / "SMSSpamCollection.txt"
    csv_path = RAW_DIR / "sms_spam.csv"

    if txt_path.exists():
        print(f"Загружаю файл: {txt_path}")
        return pd.read_csv(txt_path, sep="\t", header=None, names=["label", "text"])

    if csv_path.exists():
        print(f"Загружаю файл: {csv_path}")
        df = pd.read_csv(csv_path)

        # Приводим возможные названия колонок к нужному виду
        rename_map = {
            "v1": "label",
            "v2": "text",
            "message": "text",
            "sms": "text",
            "class": "label",
        }
        df = df.rename(columns=rename_map)

        if "label" not in df.columns or "text" not in df.columns:
            raise ValueError("В sms_spam.csv должны быть колонки label и text.")

        return df[["label", "text"]]

    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    try:
        print("Локальный файл SMS Spam Collection не найден.")
        print("Пробую загрузить открытый файл sms.tsv...")
        df = pd.read_csv(url, sep="\t", header=None, names=["label", "text"])
        df.to_csv(txt_path, sep="\t", index=False, header=False)
        print(f"Файл сохранён: {txt_path}")
        return df
    except Exception as error:
        print("Не удалось загрузить датасет из интернета.")
        print("Будет создан демонстрационный набор данных, чтобы код запускался без ошибок.")
        print("Причина:", error)
        return create_demo_sms_data()


def clean_text_for_demo(text: str) -> str:
    """Маскирует ссылки и телефоны для безопасного вывода примеров."""
    text = re.sub(r"http\S+|www\.\S+", "<URL>", text)
    text = re.sub(r"\+?\d[\d\-\s]{7,}\d", "<PHONE>", text)
    return text


def tokenize(text: str) -> list[str]:
    """Простая токенизация английского текста."""
    words = re.findall(r"[a-zA-Z]+", text.lower())
    return [w for w in words if w not in STOP_WORDS and len(w) > 2]


def main() -> None:
    df = load_sms_data()

    # Приведение к единому формату
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str)

    print("\nПервые строки датасета:")
    print(df.head())

    print("\nРазмерность:")
    print(df.shape)

    print("\nИнформация о датасете:")
    print(df.info())

    print("\nПропуски:")
    print(df.isna().sum())

    print("\nКоличество дубликатов:")
    print(df.duplicated().sum())

    print("\nРаспределение классов:")
    class_counts = df["label"].value_counts()
    print(class_counts)

    df["message_length"] = df["text"].str.len()
    df["word_count"] = df["text"].apply(lambda x: len(tokenize(x)))
    df["safe_text"] = df["text"].apply(clean_text_for_demo)

    print("\nСтатистика длины сообщений:")
    print(df.groupby("label")["message_length"].describe())

    # График баланса классов
    plt.figure(figsize=(7, 5))
    class_counts.plot(kind="bar", edgecolor="black")
    plt.title("Распределение сообщений по классам")
    plt.xlabel("Класс")
    plt.ylabel("Количество сообщений")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter4_class_balance.png", dpi=300)
    plt.show()

    # Распределение длины сообщений
    plt.figure(figsize=(8, 5))
    for label in sorted(df["label"].unique()):
        subset = df[df["label"] == label]
        plt.hist(subset["message_length"], bins=30, alpha=0.6, label=label)

    plt.title("Распределение длины сообщений")
    plt.xlabel("Длина сообщения, символы")
    plt.ylabel("Частота")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter4_message_length_distribution.png", dpi=300)
    plt.show()

    # Boxplot длины сообщений
    plt.figure(figsize=(7, 5))
    df.boxplot(column="message_length", by="label")
    plt.title("Сравнение длины сообщений по классам")
    plt.suptitle("")
    plt.xlabel("Класс")
    plt.ylabel("Длина сообщения, символы")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter4_message_length_boxplot.png", dpi=300)
    plt.show()

    # Частые слова
    print("\nСамые частые слова по классам:")
    frequent_words_by_class = {}

    for label in sorted(df["label"].unique()):
        words = []
        for text in df.loc[df["label"] == label, "text"]:
            words.extend(tokenize(text))

        counter = Counter(words)
        frequent_words_by_class[label] = counter.most_common(20)

        print(f"\nКласс {label}:")
        for word, count in frequent_words_by_class[label]:
            print(f"{word}: {count}")

    # Разбиение train / val / test в пропорции 70 / 15 / 15
    # Стратификация сохраняет долю spam и ham в каждой части.
    try:
        train_df, temp_df = train_test_split(
            df,
            test_size=0.30,
            random_state=42,
            stratify=df["label"],
        )

        val_df, test_df = train_test_split(
            temp_df,
            test_size=0.50,
            random_state=42,
            stratify=temp_df["label"],
        )
    except ValueError:
        # Для очень маленького демонстрационного датасета stratify может не сработать.
        train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42)

    train_path = PROCESSED_DIR / "train.csv"
    val_path = PROCESSED_DIR / "val.csv"
    test_path = PROCESSED_DIR / "test.csv"

    train_df[["text", "label"]].to_csv(train_path, index=False)
    val_df[["text", "label"]].to_csv(val_path, index=False)
    test_df[["text", "label"]].to_csv(test_path, index=False)

    print("\nРазмеры частей выборки:")
    print(f"train: {train_df.shape}")
    print(f"val:   {val_df.shape}")
    print(f"test:  {test_df.shape}")

    print("\nРаспределение классов в train:")
    print(train_df["label"].value_counts())

    print("\nРаспределение классов в val:")
    print(val_df["label"].value_counts())

    print("\nРаспределение классов в test:")
    print(test_df["label"].value_counts())

    # Сохранение отчёта
    report_path = PROCESSED_DIR / "chapter4_text_summary.txt"
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("Глава 4. Первичный анализ текстовых данных\n")
        file.write(f"Размерность: {df.shape}\n")
        file.write(f"Пропуски:\n{df.isna().sum()}\n")
        file.write(f"Дубликаты: {df.duplicated().sum()}\n")
        file.write("\nРаспределение классов:\n")
        file.write(str(class_counts))
        file.write("\n\nСтатистика длины сообщений:\n")
        file.write(str(df.groupby("label")["message_length"].describe()))
        file.write("\n\nРазмеры частей выборки:\n")
        file.write(f"train: {train_df.shape}\n")
        file.write(f"val: {val_df.shape}\n")
        file.write(f"test: {test_df.shape}\n")
        file.write("\n\nСамые частые слова:\n")
        for label, words in frequent_words_by_class.items():
            file.write(f"\nКласс {label}:\n")
            for word, count in words:
                file.write(f"{word}: {count}\n")

    print(f"\nФайлы train/val/test сохранены в папку: {PROCESSED_DIR}")
    print(f"Краткий отчёт сохранён: {report_path}")
    print("Графики сохранены в папку images.")


if __name__ == "__main__":
    main()
