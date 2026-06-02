# Глава 1. Первичный анализ табличных данных
# Датасет: Medical Cost Personal Dataset
# Цель: анализ данных для прогнозирования стоимости медицинской страховки

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
IMAGES_DIR = ROOT / "images"
IMAGES_DIR.mkdir(exist_ok=True, parents=True)


def load_insurance_data() -> pd.DataFrame:
    """Загружает insurance.csv. Если файла нет, пробует скачать открытый пример.
    Если скачать не получилось, создаёт демонстрационный датасет.
    """
    local_path = RAW_DIR / "insurance.csv"

    if local_path.exists():
        print(f"Загружаю файл: {local_path}")
        return pd.read_csv(local_path)

    url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
    try:
        print("Файл insurance.csv не найден. Пробую загрузить датасет из открытого источника...")
        df = pd.read_csv(url)
        df.to_csv(local_path, index=False)
        print(f"Файл сохранён в {local_path}")
        return df
    except Exception as error:
        print("Не удалось загрузить датасет из интернета.")
        print("Будет создан демонстрационный набор данных, чтобы код запускался без ошибок.")
        print("Причина:", error)

        rng = np.random.default_rng(42)
        n = 1338
        age = rng.integers(18, 65, n)
        sex = rng.choice(["female", "male"], n)
        bmi = np.clip(rng.normal(30.6, 6.1, n), 15, 55).round(2)
        children = rng.choice([0, 1, 2, 3, 4, 5], n, p=[0.42, 0.24, 0.18, 0.12, 0.03, 0.01])
        smoker = rng.choice(["no", "yes"], n, p=[0.795, 0.205])
        region = rng.choice(["northeast", "northwest", "southeast", "southwest"], n)

        charges = (
            1500
            + age * 220
            + bmi * 120
            + children * 450
            + np.where(smoker == "yes", 22000, 0)
            + rng.normal(0, 4500, n)
        )
        charges = np.clip(charges, 1000, None).round(2)

        return pd.DataFrame({
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "children": children,
            "smoker": smoker,
            "region": region,
            "charges": charges
        })


def iqr_outliers(series: pd.Series) -> pd.Series:
    """Возвращает True для выбросов по методу межквартильного размаха."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    return (series < low) | (series > high)


def save_histogram(df: pd.DataFrame, column: str, title: str, xlabel: str, filename: str, bins: int = 25) -> None:
    plt.figure(figsize=(8, 5))
    plt.hist(df[column], bins=bins, edgecolor="black")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Частота")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / filename, dpi=300)
    plt.show()


def main() -> None:
    df = load_insurance_data()

    print("\nПервые строки датасета:")
    print(df.head())

    print("\nИнформация о датасете:")
    print(df.info())

    print("\nРазмерность датасета:")
    print(df.shape)

    print("\nОсновные статистики числовых признаков:")
    print(df.describe())

    print("\nКоличество пропусков по признакам:")
    print(df.isna().sum())

    print("\nКоличество дубликатов:")
    print(df.duplicated().sum())

    print("\nКоличество уникальных значений в категориальных признаках:")
    for col in ["sex", "smoker", "region"]:
        if col in df.columns:
            print(f"\n{col}:")
            print(df[col].value_counts())

    print("\nВыбросы по методу межквартильного размаха:")
    for col in ["age", "bmi", "charges"]:
        outliers = iqr_outliers(df[col])
        print(f"{col}: {outliers.sum()} выбросов, доля = {outliers.mean():.3f}")

    save_histogram(
        df,
        "age",
        "Распределение возраста",
        "Возраст, лет",
        "chapter1_age_distribution.png",
        bins=20,
    )

    save_histogram(
        df,
        "bmi",
        "Распределение индекса массы тела",
        "BMI",
        "chapter1_bmi_distribution.png",
        bins=25,
    )

    save_histogram(
        df,
        "charges",
        "Распределение страховых расходов",
        "Расходы, USD",
        "chapter1_charges_distribution.png",
        bins=30,
    )

    # Категориальные признаки
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, ["sex", "smoker", "region"]):
        df[col].value_counts().plot(kind="bar", ax=ax, edgecolor="black")
        ax.set_title(f"Распределение признака {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Количество")
        ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter1_categorical_distribution.png", dpi=300)
    plt.show()

    # Сравнение расходов у курящих и некурящих
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x="smoker", y="charges")
    plt.title("Расходы по признаку курения")
    plt.xlabel("Курение")
    plt.ylabel("Расходы, USD")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter1_charges_by_smoker.png", dpi=300)
    plt.show()

    # Связь возраста и расходов
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="age", y="charges", hue="smoker", alpha=0.8)
    plt.title("Связь возраста и расходов с учётом курения")
    plt.xlabel("Возраст, лет")
    plt.ylabel("Расходы, USD")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter1_age_charges_smoker.png", dpi=300)
    plt.show()

    # Кодирование категориальных признаков для корреляции
    df_encoded = df.copy()
    df_encoded["sex"] = df_encoded["sex"].map({"female": 0, "male": 1})
    df_encoded["smoker"] = df_encoded["smoker"].map({"no": 0, "yes": 1})
    df_encoded["region"] = df_encoded["region"].astype("category").cat.codes

    corr = df_encoded.corr(numeric_only=True)

    print("\nКорреляционная матрица:")
    print(corr)

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", square=True)
    plt.title("Тепловая карта корреляций признаков")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter1_correlation_heatmap.png", dpi=300)
    plt.show()

    # Сохранение краткого отчёта
    report_path = ROOT / "data" / "processed" / "chapter1_tabular_summary.txt"
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("Глава 1. Первичный анализ табличных данных\n")
        file.write(f"Размерность: {df.shape}\n")
        file.write(f"Пропуски:\n{df.isna().sum()}\n")
        file.write(f"Дубликаты: {df.duplicated().sum()}\n")
        file.write("Выбросы по IQR:\n")
        for col in ["age", "bmi", "charges"]:
            outliers = iqr_outliers(df[col])
            file.write(f"{col}: {outliers.sum()} ({outliers.mean():.3f})\n")
        file.write("\nКорреляция с charges:\n")
        file.write(str(corr["charges"].sort_values(ascending=False)))

    print(f"\nКраткий отчёт сохранён: {report_path}")
    print("Графики сохранены в папку images.")


if __name__ == "__main__":
    main()
