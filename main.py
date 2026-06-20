import cv2
import numpy as np


def merge_lines(lines, gap=15):
    lines = sorted(lines)

    merged = []

    for p in lines:
        if len(merged) == 0:
            merged.append(p)
        elif abs(p - merged[-1]) > gap:
            merged.append(p)

    return merged


def detect_grid_size(warped):

    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    edges = cv2.Canny(
        blur,
        30,
        120
    )

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=50,
        minLineLength=80,
        maxLineGap=20
    )

    vertical_pos = []
    horizontal_pos = []

    if lines is not None:

        for line in lines:

            x1, y1, x2, y2 = line[0]

            # Vertical line
            if abs(x1 - x2) < 10:
                vertical_pos.append(x1)

            # Horizontal line
            elif abs(y1 - y2) < 10:
                horizontal_pos.append(y1)

    def merge(vals, gap=20):

        vals = sorted(vals)

        merged = []

        for v in vals:

            if not merged:
                merged.append(v)

            elif abs(v - merged[-1]) > gap:
                merged.append(v)

        return merged

    vertical_pos = merge(vertical_pos)
    horizontal_pos = merge(horizontal_pos)

    cols = max(1, len(vertical_pos) - 1)
    rows = max(1, len(horizontal_pos) - 1)

    return rows, cols


cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    display = frame.copy()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blur,
        50,
        150
    )

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    biggest = None
    max_area = 0

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area > 5000:

            peri = cv2.arcLength(
                cnt,
                True
            )

            approx = cv2.approxPolyDP(
                cnt,
                0.02 * peri,
                True
            )

            if len(approx) == 4 and area > max_area:

                biggest = approx
                max_area = area

    if biggest is not None:

        cv2.drawContours(
            display,
            [biggest],
            -1,
            (0, 255, 0),
            3
        )

        pts = biggest.reshape(
            4,
            2
        ).astype(np.float32)

        pts = pts[np.argsort(pts[:, 1])]

        top = pts[:2]
        bottom = pts[2:]

        top = top[np.argsort(top[:, 0])]
        bottom = bottom[np.argsort(bottom[:, 0])]

        ordered = np.array([
            top[0],
            top[1],
            bottom[0],
            bottom[1]
        ], dtype=np.float32)

        WIDTH = 800
        HEIGHT = 400

        dst = np.array([
            [0, 0],
            [WIDTH, 0],
            [0, HEIGHT],
            [WIDTH, HEIGHT]
        ], dtype=np.float32)

        matrix = cv2.getPerspectiveTransform(
            ordered,
            dst
        )

        warped = cv2.warpPerspective(
            frame,
            matrix,
            (WIDTH, HEIGHT)
        )

        rows, cols = detect_grid_size(warped)
        print("Rows:", rows, "Cols:", cols)

        hsv = cv2.cvtColor(
            warped,
            cv2.COLOR_BGR2HSV
        )

        lower_red1 = np.array([0, 100, 100])
        upper_red1 = np.array([10, 255, 255])

        lower_red2 = np.array([170, 100, 100])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(
            hsv,
            lower_red1,
            upper_red1
        )

        mask2 = cv2.inRange(
            hsv,
            lower_red2,
            upper_red2
        )

        red_mask = cv2.add(
            mask1,
            mask2
        )

        cell_w = WIDTH // cols
        cell_h = HEIGHT // rows

        binary_string = ""

        for r in range(rows):

            for c in range(cols):

                x = c * cell_w
                y = r * cell_h

                roi = red_mask[
                    y:y + cell_h,
                    x:x + cell_w
                ]

                red_pixels = cv2.countNonZero(
                    roi
                )

                cell_area = cell_w * cell_h

                red_ratio = red_pixels / cell_area

                if red_ratio > 0.25:
                    bit = "1"
                else:
                    bit = "0"

                binary_string += bit
                cv2.rectangle(
                    warped,
                    (x, y),
                    (x + cell_w, y + cell_h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    warped,
                    bit,
                    (x + 15, y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2
                )

        decimal_value = int(binary_string, 2)

        cv2.putText(
            warped,
            f"Grid: {rows}x{cols}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            warped,
            f"Decimal: {decimal_value}",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "Warped Card",
            warped
        )

    cv2.imshow(
        "Camera",
        display
    )

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()