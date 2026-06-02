# Глава 2. Первичный анализ временных рядов
# Датасет: Ball Bearing Vibration and Temperature Run-to-Failure Dataset
# Цель: анализ температуры и вибрации для раннего обнаружения перегрева подшипника

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
IMAGES_DIR = ROOT / "images"
IMAGES_DIR.mkdir(exist_ok=True, parents=True)
PROCESSED_DIR.mkdir(exist_ok=True, parents=True)


def create_demo_bearing_data() -> pd.DataFrame:
    """Создаёт демонстрационный временной ряд, похожий на данные подшипника."""
    rng = np.random.default_rng(42)
    n = 128
    time = pd.date_range("2022-06-20 00:00:00", periods=n, freq="h")
    x = np.arange(n)

    t_bearing = 35 + 0.13 * x + 0.0022 * x ** 2 + rng.normal(0, 0.8, n)
    t_ambient = 25 + 0.4 * np.sin(2 * np.pi * x / 24) + rng.normal(0, 0.25, n)
    vib_x = 0.9 + 0.018 * x + 0.00045 * x ** 2 + rng.normal(0, 0.25, n)
    vib_y = 0.8 + 0.015 * x + 0.00035 * x ** 2 + rng.normal(0, 0.20, n)

    # Усиление роста в конце испытания
    t_bearing[-20:] += np.linspace(0, 9, 20)
    vib_x[-20:] += np.linspace(0, 3, 20)
    vib_y[-20:] += np.linspace(0, 2.5, 20)

    return pd.DataFrame({
        "time": time,
        "T_bearing": t_bearing.round(2),
        "T_ambient": t_ambient.round(2),
        "Vib_X": vib_x.round(2),
        "Vib_Y": vib_y.round(2),
    })


def load_bearing_data() -> pd.DataFrame:
    """Загружает bearing.csv или создаёт демонстрационные данные."""
    local_path = RAW_DIR / "bearing.csv"

    if local_path.exists():
        print(f"Загружаю файл: {local_path}")
        df = pd.read_csv(local_path)
    else:
        print("Файл data/raw/bearing.csv не найден.")
        print("Будет создан демонстрационный временной ряд, чтобы код запускался без ошибок.")
        df = create_demo_bearing_data()
        df.to_csv(local_path, index=False)
        print(f"Демонстрационный файл сохранён: {local_path}")

    # Проверяем и приводим названия колонок
    rename_map = {
        "timestamp": "time",
        "date": "time",
        "bearing_temperature": "T_bearing",
        "ambient_temperature": "T_ambient",
        "vibration_x": "Vib_X",
        "vibration_y": "Vib_Y",
    }
    df = df.rename(columns=rename_map)

    required_columns = ["time", "T_bearing", "T_ambient", "Vib_X", "Vib_Y"]
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(
            "В файле bearing.csv не хватает колонок: "
            + ", ".join(missing)
            + ". Нужные колонки: time, T_bearing, T_ambient, Vib_X, Vib_Y"
        )

    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)

    return df


def z_score_outliers(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Возвращает True для выбросов по правилу трёх сигм."""
    z = (series - series.mean()) / series.std(ddof=0)
    return z.abs() > threshold


def calculate_snr_db(signal: pd.Series, residual: pd.Series) -> float:
    """Считает отношение сигнал/шум в децибелах."""
    signal_power = np.nanmean(np.asarray(signal) ** 2)
    noise_power = np.nanmean(np.asarray(residual) ** 2)
    if noise_power == 0:
        return float("inf")
    return 10 * np.log10(signal_power / noise_power)


def main() -> None:
    df = load_bearing_data()

    print("\nПервые строки временного ряда:")
    print(df.head())

    print("\nИнформация о датасете:")
    print(df.info())

    print("\nРазмерность:")
    print(df.shape)

    print("\nПропуски:")
    print(df.isna().sum())

    numeric_cols = ["T_bearing", "T_ambient", "Vib_X", "Vib_Y"]

    print("\nОсновные статистики:")
    print(df[numeric_cols].describe())

    print("\nВыбросы по правилу трёх сигм:")
    for col in numeric_cols:
        outliers = z_score_outliers(df[col])
        print(f"{col}: {outliers.sum()} выбросов")

    # Температуры во времени
    plt.figure(figsize=(10, 5))
    plt.plot(df["time"], df["T_bearing"], label="Температура подшипника")
    plt.plot(df["time"], df["T_ambient"], label="Температура окружающей среды")
    plt.axhline(70, linestyle="--", label="Порог предупреждения 70°C")
    plt.axhline(85, linestyle="--", label="Критический порог 85°C")
    plt.title("Температурные каналы во времени")
    plt.xlabel("Время")
    plt.ylabel("Температура, °C")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter2_temperature_time.png", dpi=300)
    plt.show()

    # Вибрации во времени
    plt.figure(figsize=(10, 5))
    plt.plot(df["time"], df["Vib_X"], label="Вибрация X")
    plt.plot(df["time"], df["Vib_Y"], label="Вибрация Y")
    plt.axhline(6, linestyle="--", label="Порог предупреждения")
    plt.axhline(9, linestyle="--", label="Критический порог")
    plt.title("Вибрационные каналы во времени")
    plt.xlabel("Время")
    plt.ylabel("Амплитуда вибрации, м/с²")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter2_vibration_time.png", dpi=300)
    plt.show()

    # Распределения температуры и вибрации
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(df["T_bearing"], bins=20, edgecolor="black")
    axes[0].set_title("Распределение температуры подшипника")
    axes[0].set_xlabel("Температура, °C")
    axes[0].set_ylabel("Частота")
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(df["Vib_X"], bins=20, edgecolor="black")
    axes[1].set_title("Распределение вибрации X")
    axes[1].set_xlabel("Вибрация, м/с²")
    axes[1].set_ylabel("Частота")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter2_distributions.png", dpi=300)
    plt.show()

    # Сравнение диапазонов
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df[numeric_cols])
    plt.title("Сравнение диапазонов значений каналов")
    plt.ylabel("Значение в исходных единицах")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter2_channel_ranges.png", dpi=300)
    plt.show()

    # Корреляция
    corr = df[numeric_cols].corr()
    print("\nКорреляционная матрица:")
    print(corr)

    plt.figure(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", square=True)
    plt.title("Тепловая карта корреляций каналов")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter2_correlation_heatmap.png", dpi=300)
    plt.show()

    # Декомпозиция
    ts = df.set_index("time")["T_bearing"]

    # Для 128 часов удобно взять период 24 часа
    period = 24 if len(ts) >= 48 else max(2, len(ts) // 4)

    decomposition = seasonal_decompose(ts, model="additive", period=period, extrapolate_trend="freq")

    fig = decomposition.plot()
    fig.set_size_inches(10, 8)
    fig.suptitle("Декомпозиция температуры подшипника", y=1.02)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter2_temperature_decomposition.png", dpi=300)
    plt.show()

    residual = decomposition.resid.dropna()
    snr_db = calculate_snr_db(ts.loc[residual.index], residual)

    print(f"\nSNR температурного ряда: {snr_db:.2f} дБ")

    plt.figure(figsize=(8, 5))
    plt.hist(residual, bins=20, edgecolor="black")
    plt.title("Распределение остатков после декомпозиции")
    plt.xlabel("Остаток, °C")
    plt.ylabel("Частота")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter2_residual_distribution.png", dpi=300)
    plt.show()

    report_path = PROCESSED_DIR / "chapter2_timeseries_summary.txt"
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("Глава 2. Первичный анализ временных рядов\n")
        file.write(f"Размерность: {df.shape}\n")
        file.write(f"Пропуски:\n{df.isna().sum()}\n")
        file.write("\nОсновные статистики:\n")
        file.write(str(df[numeric_cols].describe()))
        file.write("\n\nКорреляционная матрица:\n")
        file.write(str(corr))
        file.write(f"\n\nSNR температурного ряда: {snr_db:.2f} дБ\n")

    print(f"\nКраткий отчёт сохранён: {report_path}")
    print("Графики сохранены в папку images.")


if __name__ == "__main__":
    main()
