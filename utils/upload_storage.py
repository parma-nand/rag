from pathlib import Path
from uuid import uuid4
import re

from fastapi import HTTPException, UploadFile, status


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return cleaned or "upload.bin"


async def save_upload_file(upload_file: UploadFile, upload_dir: str, max_size_mb: int) -> Path:
    target_dir = Path(upload_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    original_name = _safe_filename(upload_file.filename or "upload.bin")
    target_path = target_dir / f"{uuid4().hex}_{original_name}"
    max_bytes = max_size_mb * 1024 * 1024

    total_bytes = 0
    chunk_size = 1024 * 1024

    with target_path.open("wb") as output:
        while True:
            chunk = await upload_file.read(chunk_size)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                output.close()
                target_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Upload too large. Maximum allowed size is {max_size_mb} MB.",
                )
            output.write(chunk)

    await upload_file.seek(0)
    return target_path
