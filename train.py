# train.py
import os
import argparse
from ultralytics import YOLO
import gcsfs


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, required=True, help='ruta al archivo data YAML o carpeta de dataset (puede ser gs://...)')
    p.add_argument('--model', type=str, default='yolov11n.pt', help='modelo inicial o nombre (p. ej. yolov11n.pt o yolov11s.pt)')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--output_dir', type=str, default='/app/output')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--gcs_output', type=str, required=True, help='Ruta completa gs://bucket/carpeta donde guardar best.pt')


    return p.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("🚀 Iniciando entrenamiento YOLOv11")
    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        project=args.output_dir,
        name='run1',
        exist_ok=True
    )

    # Ruta al modelo best.pt generado por Ultralytics
    best_model_path = os.path.join(args.output_dir, 'run1', 'weights', 'best.pt')

    if os.path.exists(best_model_path):
        print(f"📦 Modelo encontrado en {best_model_path}")
        upload_to_gcs(best_model_path, args.gcs_output)
    else:
        print("⚠️ No se encontró el archivo best.pt")

if __name__ == '__main__':
    main()



def upload_to_gcs(local_path, gcs_path):
    """Sube un archivo local a Google Cloud Storage"""
    fs = gcsfs.GCSFileSystem()
    with open(local_path, 'rb') as fsrc:
        with fs.open(gcs_path, 'wb') as fdst:
            fdst.write(fsrc.read())
    print(f"✅ Archivo subido correctamente a {gcs_path}")






