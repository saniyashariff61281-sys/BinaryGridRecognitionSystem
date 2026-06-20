import cv2
import numpy as np

img = cv2.imread("grid_sample.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(
    gray,
    150,
    255,
    cv2.THRESH_BINARY_INV
)

vertical_kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (1, 30)
)

horizontal_kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (30, 1)
)

vertical = cv2.morphologyEx(
    thresh,
    cv2.MORPH_OPEN,
    vertical_kernel
)

horizontal = cv2.morphologyEx(
    thresh,
    cv2.MORPH_OPEN,
    horizontal_kernel
)

grid = cv2.add(vertical, horizontal)

cv2.imshow("Grid", grid)

cv2.waitKey(0)
cv2.destroyAllWindows()