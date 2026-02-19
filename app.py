import asyncio
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from rembg import remove, new_session
from PIL import Image, ImageFilter, ImageOps

import io
import os
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, distance_transform_edt

app = FastAPI(title="Quitar Fondo", version="1.0")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

SESSION_PRODUCTO = new_session("u2net")
SESSION_CARNET = new_session("u2net_human_seg")

SEM = asyncio.Semaphore(2)

SESSIONS = {
    "producto": SESSION_PRODUCTO,
    "carnet": SESSION_CARNET
}

MAX_PIXELS = 20_000_000  
MAX_SIDE_PRODUCTO = 1024
MAX_SIDE_CARNET = 1024


def aplicar_fondo_blanco(img_rgba: Image.Image) -> Image.Image:
    """Aplica fondo blanco (#FFFFFF) a imagen RGBA"""
    if img_rgba.mode != "RGBA":
        img_rgba = img_rgba.convert("RGBA")
    fondo = Image.new("RGBA", img_rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(fondo, img_rgba)


""" def validar_imagen(img: Image.Image):
    if img.width * img.height > MAX_PIXELS:
        raise HTTPException(413, "Imagen demasiado grande") """
    
def validar_imagen(img: Image.Image):
    if img.width * img.height > MAX_PIXELS:
        raise HTTPException(413, "Imagen demasiado grande (demasiados píxeles)")
    
def preprocesar(img: Image.Image, tipo: str) -> Image.Image:
    # Corrige rotación EXIF (celulares)
    img = ImageOps.exif_transpose(img)

    if img.mode != "RGB":
        img = img.convert("RGB")

    max_side = MAX_SIDE_CARNET if tipo == "carnet" else MAX_SIDE_PRODUCTO
    w, h = img.size
    m = max(w, h)

    if m > max_side:
        scale = max_side / float(m)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

    return img


def hacer_crop_carnet(img: Image.Image) -> Image.Image:
    """
    Realiza crop inteligente para carnet (rostro + hombros)
    Mantiene proporción 200x300 (2:3 = 0.667)
    """
    img_width, img_height = img.size
    target_ratio = 200 / 300  # 0.667
    crop_height = int(img_width / target_ratio)
    if crop_height > img_height:
        crop_height = img_height
    # Recorte desde la parte superior, siempre dejando fuera la parte inferior sobrante
    top = 0
    bottom = crop_height
    cropped = img.crop((0, top, img_width, bottom))
    print(f"Carnet crop superior: {img_width}x{crop_height} (top: {top}, bottom: {bottom}) (original: {img_width}x{img_height})")
    return cropped


def redimensionar_imagen(img: Image.Image, width: int, height: int) -> Image.Image:
    """
    Redimensiona la imagen exactamente al tamaño solicitado, SIN centrar en un canvas ni agregar bordes.
    """
    if width == 300 and height == 300:
        ratio = min(width / img.width, height / img.height)
        new_width = int(img.width * ratio)
        new_height = int(img.height * ratio)
        img_resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        if img.mode == "RGBA":
            canvas = Image.new("RGBA", (width, height), (255, 255, 255, 0))
            x = (width - new_width) // 2
            y = (height - new_height) // 2
            canvas.paste(img_resized, (x, y), img_resized)
        else:
            canvas = Image.new("RGB", (width, height), (255, 255, 255))
            x = (width - new_width) // 2
            y = (height - new_height) // 2
            canvas.paste(img_resized, (x, y))
        return canvas
    img_resized = img.resize((width, height), Image.Resampling.LANCZOS)
    return img_resized


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


def quitar_fondo(img: Image.Image, tipo: str) -> Image.Image:
    """Elimina fondo usando rembg con configuración según tipo de imagen"""
    session = SESSIONS.get(tipo)

    if not session:
        raise HTTPException(400, "tipoImagen inválido")

    img = img.filter(ImageFilter.SHARPEN)

    if tipo == "carnet":
        fg, bg, erode = 235, 5, 2
    else:
        fg, bg, erode = 245, 5, 2

    out = remove(
        img,
        session=session,
        alpha_matting=True,
        alpha_matting_foreground_threshold=fg,
        alpha_matting_background_threshold=bg,
        alpha_matting_erode_size=erode
    )

    arr = np.asarray(out, dtype=np.float32) / 255.0
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]

    alpha = median_filter(alpha, 3)
    dist = distance_transform_edt(alpha > 0.6)
    alpha = np.where(dist < 10, gaussian_filter(alpha, 1.2), gaussian_filter(alpha, 0.4))
    alpha = np.clip(alpha, 0, 1)
    alpha = np.power(alpha, 1.15)
    alpha = (alpha > 0.05) * alpha
    alpha[alpha < 0.08] = 0

    rgba = np.dstack([
        (rgb * 255).astype(np.uint8),
        (alpha * 255).astype(np.uint8)
    ])

    return Image.fromarray(rgba, "RGBA")


@app.post("/quitar_fondo/")
async def quitar_fondo_endpoint(
    files: list[UploadFile] = File(...),
    formato: str = Form("PNG"),
    tipoImagen: str = Form("producto"),
    width: str = Form("300"),
    height: str = Form("300")
):
    """Endpoint principal: recibe imagen, quita fondo, redimensiona y retorna"""
    
    try:
        width = int(width)
        height = int(height)
    except (ValueError, TypeError):
        width = 300
        height = 300

    if width == 200 and height == 300 and tipoImagen != "carnet":
        tipoImagen = "carnet"
    
    print(f"\n{'='*60}")
    print(f"[ENDPOINT] Parámetros recibidos:")
    print(f"  FILES: {len(files)}")
    print(f"  FORMATO: '{formato}' (tipo: {type(formato).__name__})")
    print(f"  TIPOIMAGEN: '{tipoImagen}' (tipo: {type(tipoImagen).__name__})")
    print(f"  WIDTH: {width}")
    print(f"  HEIGHT: {height}")
    print(f"{'='*60}\n")

    if not files:
        raise HTTPException(400, "No se envió imagen")

    formato = formato.upper()
    if formato not in ("PNG", "JPG"):
        raise HTTPException(400, "Formato no soportado")

    file = files[0]

    results = []
    async with SEM:
        for file in files:
            with Image.open(io.BytesIO(await file.read())) as img:
                # Reducir resolución ANTES de cualquier otro proceso
                if tipoImagen == "carnet":
                    img = preprocesar(img, tipoImagen)
                    img = hacer_crop_carnet(img)
                else:
                    img = preprocesar(img, tipoImagen)
                validar_imagen(img)
                result = quitar_fondo(img, tipoImagen)
                if formato == "JPG":
                    result = aplicar_fondo_blanco(result)
                    result = result.convert("RGB")
                result = redimensionar_imagen(result, width, height)
                buf = io.BytesIO()
                if formato == "JPG":
                    result.save(buf, "JPEG", quality=95)
                    media = "image/jpeg"
                    print(f"[SAVE] JPG: {width}x{height} con fondo blanco")
                else:
                    result.save(buf, "PNG")
                    media = "image/png"
                    print(f"[SAVE] PNG: {width}x{height} con transparencia")
                buf.seek(0)
                results.append((buf, media))
    if len(results) == 1:
        buf, media = results[0]
        return StreamingResponse(buf, media_type=media)
    else:
        import zipfile
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            for idx, (buf, media) in enumerate(results):
                ext = ".jpg" if media == "image/jpeg" else ".png"
                zf.writestr(f"output_{idx+1}{ext}", buf.getvalue())
        zip_buf.seek(0)
        return StreamingResponse(zip_buf, media_type="application/zip")


# Nuevo endpoint /remove
@app.post("/remove")
async def remove_endpoint(
    files: list[UploadFile] = File(...),
    formato: str = Form("PNG"),
    tipoImagen: str = Form("producto"),
    width: str = Form("300"),
    height: str = Form("300")
):
    # Mismo proceso que quitar_fondo_endpoint
    try:
        width = int(width)
        height = int(height)
    except (ValueError, TypeError):
        width = 300
        height = 300

    if width == 200 and height == 300 and tipoImagen != "carnet":
        tipoImagen = "carnet"

    print(f"\n{'='*60}")
    print(f"[REMOVE ENDPOINT] Parámetros recibidos:")
    print(f"  FILES: {len(files)}")
    print(f"  FORMATO: '{formato}' (tipo: {type(formato).__name__})")
    print(f"  TIPOIMAGEN: '{tipoImagen}' (tipo: {type(tipoImagen).__name__})")
    print(f"  WIDTH: {width}")
    print(f"  HEIGHT: {height}")
    print(f"{'='*60}\n")

    if not files:
        raise HTTPException(400, "No se envió imagen")

    formato = formato.upper()
    if formato not in ("PNG", "JPG"):
        raise HTTPException(400, "Formato no soportado")

    file = files[0]

    with Image.open(io.BytesIO(await file.read())) as img:
        img = img.convert("RGB")
        validar_imagen(img)

        result = quitar_fondo(img, tipoImagen)

        if tipoImagen == "carnet":
            result = hacer_crop_carnet(result)

        if formato == "JPG":
            result = aplicar_fondo_blanco(result)
            result = result.convert("RGB")

        result = redimensionar_imagen(result, width, height)

        buf = io.BytesIO()
        if formato == "JPG":
            result.save(buf, "JPEG", quality=95)
            media = "image/jpeg"
            print(f"[SAVE] JPG: {width}x{height} con fondo blanco")
        else:
            result.save(buf, "PNG")
            media = "image/png"
            print(f"[SAVE] PNG: {width}x{height} con transparencia")

        buf.seek(0)
        return StreamingResponse(buf, media_type=media)
    
    
@app.post("/remove-product")
async def remove_product_endpoint(
    file: UploadFile = File(...)
):
    with Image.open(io.BytesIO(await file.read())) as img:
        img = img.convert("RGB")
        validar_imagen(img)
        result = quitar_fondo(img, "producto")
        result = redimensionar_imagen(result, 300, 300)
        buf = io.BytesIO()
        result.save(buf, "PNG")
        buf.seek(0)
        return StreamingResponse(buf, media_type="image/png")

# Endpoint para quitar fondo, poner fondo blanco y tamaño carnet (200x300, JPG)
@app.post("/remove-carnet")
async def remove_carnet_endpoint(
    file: UploadFile = File(...)
):
    with Image.open(io.BytesIO(await file.read())) as img:
        img = img.convert("RGB")
        validar_imagen(img)
        result = quitar_fondo(img, "carnet")
        result = hacer_crop_carnet(result)
        result = aplicar_fondo_blanco(result)
        result = result.convert("RGB")
        result = redimensionar_imagen(result, 200, 300)
        buf = io.BytesIO()
        result.save(buf, "JPEG", quality=95)
        buf.seek(0)
        return StreamingResponse(buf, media_type="image/jpeg")