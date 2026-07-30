from stl import mesh


def convert_to_binary(filepath):
    try:
        # Пытаемся загрузить как ASCII
        bag_mesh = mesh.Mesh.from_file(filepath)
        # Сохраняем как бинарный
        bag_mesh.save(filepath)
        print("Файл успешно сконвертирован в бинарный формат!")
    except Exception as e:
        print(f"Ошибка: {e}")


# check_stl_format.py
def check_stl_format(filepath):
    with open(filepath, 'rb') as f:
        header = f.read(80)
        # Пропускаем 80 байт заголовка
        f.seek(80)
        # Читаем количество треугольников (4 байта)
        tri_count_bytes = f.read(4)
        if len(tri_count_bytes) < 4:
            print("Файл слишком маленький")
            return
        
        import struct
        tri_count = struct.unpack('<I', tri_count_bytes)[0]
        
        # Проверяем размер файла
        f.seek(0, 2)
        file_size = f.tell()
        expected_size = 84 + tri_count * 50  # 80 + 4 + (50 * triangles)
        
        print(f"Количество треугольников: {tri_count}")
        print(f"Размер файла: {file_size} байт")
        print(f"Ожидаемый размер для бинарного: {expected_size} байт")
        
        if tri_count == 0:
            print("❌ Файл поврежден или это ASCII формат")
            print("Конвертирую в бинарный формат")
            convert_to_binary(filepath)
        elif file_size == expected_size:
            print("✅ Файл в бинарном формате")
        else:
            print("⚠️ Возможно файл в ASCII формате или поврежден")
            print("Конвертирую в бинарный формат")
            convert_to_binary(filepath)



if __name__ == "__main__": 
    check_stl_format('blender_/models/bag.stl')
