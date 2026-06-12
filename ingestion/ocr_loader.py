import cv2
import numpy as np
import pytesseract
from PIL import Image


class OCRLoader:
    def preprocess(self, image: Image.Image) -> np.ndarray:
        img = np.array(image)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        denoised = cv2.fastNlMeansDenoising(gray, h=10)
        _, thresholded = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresholded

    def extract_from_image(self, image: Image.Image) -> str:
        processed = self.preprocess(image)
        return pytesseract.image_to_string(processed)
