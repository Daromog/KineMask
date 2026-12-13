import cv2
import numpy as np

# Parámetros del video
input_image_path = "..../example_mask.png"
output_video_path = ".../output_example_mask.mp4"
duracion_segundos = 6
fps = 60  # Fotogramas por segundo
num_frames = duracion_segundos * fps

# Cargar imagen
imagen = cv2.imread(input_image_path)

# Verificar que la imagen se haya cargado
if imagen is None:
    raise FileNotFoundError(f"No se pudo cargar la imagen en: {input_image_path}")

alto, ancho, _ = imagen.shape

# Definir el codec y crear el objeto VideoWriter
fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # Codec para .mp4
video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (ancho, alto))

# Escribir la misma imagen varias veces (un video estático)
for _ in range(num_frames):
    video_writer.write(imagen)

# Liberar el objeto de escritura
video_writer.release()

print(f"Video guardado en: {output_video_path}")