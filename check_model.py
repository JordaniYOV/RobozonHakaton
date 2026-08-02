import os
from stl import mesh


def convert_to_binary(filepath):
    """Конвертирует STL файл из ASCII в бинарный формат."""
    try:
        # Пытаемся загрузить как ASCII
        bag_mesh = mesh.Mesh.from_file(filepath)
        # Сохраняем как бинарный
        bag_mesh.save(filepath)
        print("✅ Файл успешно сконвертирован в бинарный формат!")
        return True
    except Exception as e:
        print(f"❌ Ошибка при конвертации: {e}")
        return False


def check_stl_format(filepath):
    """Проверяет формат STL файла и конвертирует если нужно."""
    with open(filepath, 'rb') as f:
        header = f.read(80)

        # Пропускаем 80 байт заголовка
        f.seek(80)

        # Читаем количество треугольников (4 байта)
        tri_count_bytes = f.read(4)
        if len(tri_count_bytes) < 4:
            print("❌ Файл слишком маленький")
            return False

        import struct
        tri_count = struct.unpack('<I', tri_count_bytes)[0]

        # Проверяем размер файла
        f.seek(0, 2)
        file_size = f.tell()
        expected_size = 84 + tri_count * 50  # 80 + 4 + (50 * triangles)

        print(f"\n📁 Проверка: {os.path.basename(filepath)}")
        print(f"  Треугольников: {tri_count}")
        print(f"  Размер файла: {file_size} байт")
        print(f"  Ожидаемый размер: {expected_size} байт")

        if tri_count == 0:
            print("  ❌ Файл поврежден или это ASCII формат")
            print("  🔧 Конвертирую в бинарный формат...")
            return convert_to_binary(filepath)
        elif file_size == expected_size:
            print("  ✅ Файл в бинарном формате")
            return True
        else:
            print("  ⚠️ Возможно файл в ASCII формате или поврежден")
            print("  🔧 Конвертирую в бинарный формат...")
            return convert_to_binary(filepath)


def process_directory(directory):
    """Проверяет все STL файлы в указанной директории."""
    stl_files = []

    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith('.stl'):
                stl_files.append(os.path.join(root, file))

    if not stl_files:
        print(f"❌ STL файлы не найдены в {directory}")
        return False

    print(f"\n🔍 Найдено {len(stl_files)} STL файлов\n")

    all_ok = True
    for filepath in stl_files:
        if not check_stl_format(filepath):
            all_ok = False
        print("-" * 50)

    if all_ok:
        print("\n✅ Все файлы в корректном формате!")
    else:
        print("\n⚠️ Некоторые файлы были конвертированы")

    return all_ok


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Конвертация STL файлов в бинарный формат")
    parser.add_argument('--dir', type=str, default='blender_/models',
                        help='Директория с STL файлами (по умолчанию: blender_/models)')
    parser.add_argument('--file', type=str, help='Конкретный файл для проверки')

    args = parser.parse_args()

    if args.file:
        # Проверка одного файла
        check_stl_format(args.file)
    else:
        # Проверка всех файлов в директории
        process_directory(args.dir)
