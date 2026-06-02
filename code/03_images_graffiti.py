# Глава 3. Первичный анализ набора изображений
# Датасет: STORM graffiti/tagging detection dataset
# Цель: анализ изображений для распознавания граффити

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
IMAGE_DATA_DIR = RAW_DIR / "graffiti_images"
PROCESSED_DIR = ROOT / "data" / "processed"
IMAGES_DIR = ROOT / "images"
IMAGES_DIR.mkdir(exist_ok=True, parents=True)
PROCESSED_DIR.mkdir(exist_ok=True, parents=True)


def create_demo_images() -> None:
    """Создаёт несколько демонстрационных изображений, если реального датасета нет."""
    IMAGE_DATA_DIR.mkdir(exist_ok=True, parents=True)

    rng = np.random.default_rng(42)
    labels = ["graffiti", "no_graffiti", "graffiti", "graffiti", "no_graffiti", "graffiti"]

    for i, label in enumerate(labels, start=1):
        width = int(rng.choice([640, 800, 1024]))
        height = int(rng.choice([480, 600, 768]))
        background = tuple(int(x) for x in rng.integers(120, 210, size=3))

        img = Image.new("RGB", (width, height), background)
        draw = ImageDraw.Draw(img)

        # Рисуем условную стену/памятник
        draw.rectangle([40, 40, width - 40, height - 40], outline=(80, 80, 80), width=5)

        if label == "graffiti":
            text = "TAG"
            x = int(width * 0.35)
            y = int(height * 0.45)
            draw.text((x, y), text, fill=(20, 20, 20))
            # Создаём простую YOLO-разметку: class x_center y_center width height
            annotation = "0 0.50 0.50 0.25 0.15\n"
            (IMAGE_DATA_DIR / f"demo_{i}.txt").write_text(annotation, encoding="utf-8")

        img.save(IMAGE_DATA_DIR / f"demo_{i}_{label}.jpg")

    print(f"Демонстрационные изображения созданы в папке: {IMAGE_DATA_DIR}")


def get_image_files() -> list[Path]:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted([p for p in IMAGE_DATA_DIR.rglob("*") if p.suffix.lower() in extensions])


def analyze_images(image_files: list[Path]) -> pd.DataFrame:
    rows = []

    for path in image_files:
        try:
            with Image.open(path) as img:
                width, height = img.size
                mode = img.mode

            annotation_path = path.with_suffix(".txt")
            has_annotation = annotation_path.exists()

            # Простейшее определение класса по названию файла
            name_lower = path.name.lower()
            if "no_graffiti" in name_lower:
                label = "no_graffiti"
            elif "graffiti" in name_lower or has_annotation:
                label = "graffiti"
            else:
                label = "unknown"

            rows.append({
                "filename": path.name,
                "path": str(path.relative_to(ROOT)),
                "width": width,
                "height": height,
                "mode": mode,
                "format": path.suffix.lower(),
                "label": label,
                "has_annotation": has_annotation,
            })

        except Exception as error:
            print(f"Не удалось открыть изображение {path}: {error}")

    return pd.DataFrame(rows)


def count_yolo_annotations(image_files: list[Path]) -> Counter:
    """Считает количество объектов в YOLO-разметке, если рядом с изображениями есть .txt файлы."""
    counter = Counter()

    for image_path in image_files:
        annotation_path = image_path.with_suffix(".txt")
        if not annotation_path.exists():
            continue

        lines = annotation_path.read_text(encoding="utf-8").strip().splitlines()

        for line in lines:
            parts = line.split()
            if not parts:
                continue
            class_id = parts[0]
            counter[class_id] += 1

    return counter


def save_examples_grid(image_files: list[Path], filename: str = "chapter3_image_examples.png") -> None:
    count = min(6, len(image_files))

    if count == 0:
        print("Нет изображений для отображения.")
        return

    selected = image_files[:count]

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.ravel()

    for ax, path in zip(axes, selected):
        with Image.open(path) as img:
            ax.imshow(img)
        ax.set_title(path.name, fontsize=8)
        ax.axis("off")

    for ax in axes[count:]:
        ax.axis("off")

    plt.suptitle("Примеры изображений из набора данных")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / filename, dpi=300)
    plt.show()


def main() -> None:
    if not IMAGE_DATA_DIR.exists() or len(get_image_files()) == 0:
        print("Папка data/raw/graffiti_images не найдена или в ней нет изображений.")
        print("Будут созданы демонстрационные изображения, чтобы код запускался без ошибок.")
        create_demo_images()

    image_files = get_image_files()

    print(f"\nКоличество изображений: {len(image_files)}")

    df = analyze_images(image_files)

    if df.empty:
        print("Изображения не найдены или не удалось их открыть.")
        return

    print("\nПервые строки таблицы с описанием изображений:")
    print(df.head())

    print("\nФорматы изображений:")
    print(df["format"].value_counts())

    print("\nРазмеры изображений:")
    print(df[["width", "height"]].describe())

    print("\nРаспределение по классам:")
    print(df["label"].value_counts())

    print("\nНаличие файлов разметки:")
    print(df["has_annotation"].value_counts())

    annotation_counts = count_yolo_annotations(image_files)
    print("\nКоличество объектов в YOLO-разметке по class_id:")
    if annotation_counts:
        for class_id, count in annotation_counts.items():
            print(f"class_id={class_id}: {count}")
    else:
        print("Разметка рядом с изображениями не найдена.")

    # График распределения форматов
    plt.figure(figsize=(7, 5))
    df["format"].value_counts().plot(kind="bar", edgecolor="black")
    plt.title("Распределение форматов изображений")
    plt.xlabel("Формат")
    plt.ylabel("Количество")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter3_image_formats.png", dpi=300)
    plt.show()

    # График размеров
    plt.figure(figsize=(7, 5))
    plt.scatter(df["width"], df["height"])
    plt.title("Размеры изображений")
    plt.xlabel("Ширина, пиксели")
    plt.ylabel("Высота, пиксели")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter3_image_sizes.png", dpi=300)
    plt.show()

    # График классов
    plt.figure(figsize=(7, 5))
    df["label"].value_counts().plot(kind="bar", edgecolor="black")
    plt.title("Распределение изображений по классам")
    plt.xlabel("Класс")
    plt.ylabel("Количество")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "chapter3_class_distribution.png", dpi=300)
    plt.show()

    save_examples_grid(image_files)

    output_csv = PROCESSED_DIR / "chapter3_image_dataset_summary.csv"
    df.to_csv(output_csv, index=False)

    report_path = PROCESSED_DIR / "chapter3_images_summary.txt"
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("Глава 3. Первичный анализ набора изображений\n")
        file.write(f"Количество изображений: {len(df)}\n")
        file.write("\nФорматы:\n")
        file.write(str(df["format"].value_counts()))
        file.write("\n\nРазмеры:\n")
        file.write(str(df[["width", "height"]].describe()))
        file.write("\n\nКлассы:\n")
        file.write(str(df["label"].value_counts()))
        file.write("\n\nНаличие разметки:\n")
        file.write(str(df["has_annotation"].value_counts()))
        file.write("\n\nКоличество объектов по class_id:\n")
        file.write(str(annotation_counts))

    print(f"\nТаблица с описанием изображений сохранена: {output_csv}")
    print(f"Краткий отчёт сохранён: {report_path}")
    print("Графики сохранены в папку images.")


if __name__ == "__main__":
    main()
